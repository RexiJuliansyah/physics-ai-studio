//! Headless offscreen WGPU renderer with automatic software-adapter fallback and aligned readback.

use std::sync::mpsc;

use sim_core::{ArenaConfig, ContestantConfig, RenderSnapshot};

use crate::camera::{Camera2D, RAID_9X16_CLEARANCE, RAID_16X9_CLEARANCE};
use crate::error::RenderError;
use crate::fx::FxState;
use crate::mesh::{MeshBuilder, VERTEX_STRIDE_BYTES};
use crate::palette::{BG_SANDSTONE_DARK, LinearColor, SURFACE};
use crate::scene::{
    HookCalloutOverlay, PreviewSelection, build_scene_mesh_selected, is_raid_layout,
};
use crate::{AspectRatio, RenderConfig, RenderTheme};

const INITIAL_VERTEX_BYTES: usize = 512 * 1024;
const INITIAL_INDEX_BYTES: usize = 256 * 1024;
const TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Headless WGPU renderer that draws `sim-core` snapshots into an offscreen `RGBA8` frame buffer.
pub struct OffscreenRenderer {
    config: RenderConfig,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    render_texture: wgpu::Texture,
    render_view: wgpu::TextureView,
    staging_buffer: wgpu::Buffer,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    index_buffer: wgpu::Buffer,
    index_capacity: usize,
    mesh: MeshBuilder,
    frame_rgba: Vec<u8>,
}

impl OffscreenRenderer {
    /// Initializes a 100% headless WGPU device, offscreen texture, and readback staging buffer.
    ///
    /// Attempts the default hardware adapter first and falls back to a software adapter if needed.
    ///
    /// # Errors
    /// Returns [`RenderError::AdapterUnavailable`] or [`RenderError::DeviceRequest`] if WGPU
    /// cannot initialize.
    #[allow(clippy::too_many_lines)]
    pub fn try_new(config: RenderConfig) -> Result<Self, RenderError> {
        Self::try_new_inner(config, None)
    }

    /// Creates a renderer and reports the adapter selected for an observed export.
    ///
    /// # Errors
    /// Returns a renderer initialization error if no suitable device is available.
    pub(crate) fn try_new_observed(
        config: RenderConfig,
        observer: &mut dyn crate::capture::CaptureObserver,
    ) -> Result<Self, RenderError> {
        Self::try_new_inner(config, Some(observer))
    }

    #[allow(clippy::too_many_lines)]
    fn try_new_inner(
        config: RenderConfig,
        observer: Option<&mut dyn crate::capture::CaptureObserver>,
    ) -> Result<Self, RenderError> {
        let (width, height) = config.dimensions();
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidConfig {
                field: "dimensions",
                reason: String::from("render width and height must be > 0"),
            });
        }

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = request_headless_adapter(&instance)?;
        if let Some(observer) = observer {
            let info = adapter.get_info();
            observer.adapter(&info.name, &format!("{:?}", info.backend));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sim-render-headless-device"),
            ..wgpu::DeviceDescriptor::default()
        }))
        .map_err(|err| RenderError::DeviceRequest(err.to_string()))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim-render-cel-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sim-render-pipeline-layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });

        let vertex_attributes = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 8,
                shader_location: 1,
            },
        ];

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sim-render-cel-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: VERTEX_STRIDE_BYTES as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &vertex_attributes,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: TEXTURE_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let render_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sim-render-offscreen-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TEXTURE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let render_view = render_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bytes_per_row = width.saturating_mul(4);
        let padded_bytes_per_row = align_to_copy_row(unpadded_bytes_per_row);
        let staging_size = u64::from(padded_bytes_per_row).saturating_mul(u64::from(height));

        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim-render-staging-readback"),
            size: staging_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let vertex_buffer = create_dynamic_buffer(
            &device,
            "sim-render-vertex-buffer",
            INITIAL_VERTEX_BYTES,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let index_buffer = create_dynamic_buffer(
            &device,
            "sim-render-index-buffer",
            INITIAL_INDEX_BYTES,
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        );

        let tight_frame_len = usize::try_from(unpadded_bytes_per_row)
            .ok()
            .and_then(|row| {
                usize::try_from(height)
                    .ok()
                    .and_then(|h| row.checked_mul(h))
            })
            .ok_or_else(|| RenderError::InvalidConfig {
                field: "dimensions",
                reason: String::from("frame buffer size overflow"),
            })?;

        Ok(Self {
            config,
            width,
            height,
            padded_bytes_per_row,
            device,
            queue,
            pipeline,
            render_texture,
            render_view,
            staging_buffer,
            vertex_buffer,
            vertex_capacity: INITIAL_VERTEX_BYTES,
            index_buffer,
            index_capacity: INITIAL_INDEX_BYTES,
            mesh: MeshBuilder::with_capacity(8_192, 16_384),
            frame_rgba: vec![0_u8; tight_frame_len],
        })
    }

    /// Returns the active [`RenderConfig`].
    #[must_use]
    pub const fn config(&self) -> RenderConfig {
        self.config
    }

    /// Renders a single [`RenderSnapshot`] into the internal tightly packed `RGBA8` frame buffer.
    ///
    /// Returns a slice of exact length `width * height * 4` with `COPY_BYTES_PER_ROW_ALIGNMENT`
    /// row padding stripped.
    ///
    /// # Errors
    /// Returns [`RenderError::Readback`] if GPU buffer mapping fails.
    pub fn render_frame(
        &mut self,
        arena: &ArenaConfig,
        contestants: &[ContestantConfig],
        snapshot: &RenderSnapshot,
        fx: &FxState,
    ) -> Result<&[u8], RenderError> {
        self.render_frame_with_banner(arena, contestants, snapshot, fx, None)
    }

    /// Renders a single [`RenderSnapshot`] with an optional 16:9 top tournament header banner.
    ///
    /// # Errors
    /// Returns [`RenderError::Readback`] if GPU buffer mapping fails.
    pub fn render_frame_with_banner(
        &mut self,
        arena: &ArenaConfig,
        contestants: &[ContestantConfig],
        snapshot: &RenderSnapshot,
        fx: &FxState,
        match_banner: Option<&str>,
    ) -> Result<&[u8], RenderError> {
        self.render_frame_with_overlays(arena, contestants, snapshot, fx, match_banner, None)
    }

    /// Renders a single [`RenderSnapshot`] with an optional top tournament header banner and
    /// optional opening [`HookCalloutOverlay`].
    ///
    /// # Errors
    /// Returns [`RenderError::Readback`] if GPU buffer mapping fails.
    pub fn render_frame_with_overlays(
        &mut self,
        arena: &ArenaConfig,
        contestants: &[ContestantConfig],
        snapshot: &RenderSnapshot,
        fx: &FxState,
        match_banner: Option<&str>,
        hook_callout: Option<HookCalloutOverlay<'_>>,
    ) -> Result<&[u8], RenderError> {
        self.render_frame_selected(
            arena,
            contestants,
            snapshot,
            fx,
            match_banner,
            hook_callout,
            None,
        )
    }

    /// Renders the production display snapshot with optional diagnostic visibility controls.
    ///
    /// # Errors
    /// Returns a readback error if GPU buffer mapping fails.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_selected(
        &mut self,
        arena: &ArenaConfig,
        contestants: &[ContestantConfig],
        snapshot: &RenderSnapshot,
        fx: &FxState,
        match_banner: Option<&str>,
        hook_callout: Option<HookCalloutOverlay<'_>>,
        selection: Option<&PreviewSelection<'_>>,
    ) -> Result<&[u8], RenderError> {
        let raid_mode = is_raid_layout(contestants, snapshot);
        let raid_clearance = raid_mode.then_some(match self.config.aspect {
            AspectRatio::Vertical9x16 => RAID_9X16_CLEARANCE,
            AspectRatio::Widescreen16x9 => RAID_16X9_CLEARANCE,
        });
        let mut cam = if let Some(clearance) = raid_clearance {
            Camera2D::fit_arena_with_clearance(self.config, arena, clearance)
        } else if match_banner.is_some() {
            Camera2D::fit_arena_with_banner(self.config, arena)
        } else {
            Camera2D::fit_arena(self.config, arena)
        };
        cam.apply_impact_camera_with_clearance(
            snapshot.tick,
            fx.shake_intensity,
            fx.camera_punch_px,
            fx.camera_zoom_mult,
            fx.is_hitstop_active(),
            arena,
            match_banner.is_some(),
            raid_clearance,
        );
        let effective_theme = if self.config.aspect == AspectRatio::Widescreen16x9
            && (match_banner.is_some() || raid_mode)
        {
            RenderTheme::Colosseum
        } else {
            self.config.theme
        };
        build_scene_mesh_selected(
            &mut self.mesh,
            cam,
            arena,
            contestants,
            snapshot,
            fx,
            effective_theme,
            match_banner,
            hook_callout,
            selection,
        );
        let clear_color = if selection.is_some() {
            SURFACE
        } else {
            match effective_theme {
                RenderTheme::Colosseum => BG_SANDSTONE_DARK,
                RenderTheme::Dark => SURFACE,
            }
        };
        self.submit_current_mesh_and_readback(clear_color)
    }

    /// Renders a custom screen-space scene constructed by `build_fn` into the internal tightly
    /// packed `RGBA8` frame buffer (`width * height * 4` bytes, padding stripped).
    ///
    /// # Errors
    /// Returns [`RenderError::Readback`] if GPU buffer mapping fails.
    pub fn render_custom_frame<F>(&mut self, build_fn: F) -> Result<&[u8], RenderError>
    where
        F: FnOnce(&mut MeshBuilder, Camera2D),
    {
        self.mesh.clear();
        let cam = Camera2D::screen_only(self.config);
        build_fn(&mut self.mesh, cam);
        self.submit_current_mesh_and_readback(SURFACE)
    }

    #[allow(clippy::too_many_lines)]
    fn submit_current_mesh_and_readback(
        &mut self,
        clear_color: LinearColor,
    ) -> Result<&[u8], RenderError> {
        let v_bytes = self.mesh.vertex_bytes();
        let i_bytes = self.mesh.index_bytes();
        let index_count = self.mesh.index_count();

        if !v_bytes.is_empty() && !i_bytes.is_empty() && index_count > 0 {
            if v_bytes.len() > self.vertex_capacity {
                let new_cap = v_bytes.len().next_power_of_two().max(INITIAL_VERTEX_BYTES);
                self.vertex_buffer = create_dynamic_buffer(
                    &self.device,
                    "sim-render-vertex-buffer",
                    new_cap,
                    wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                );
                self.vertex_capacity = new_cap;
            }
            if i_bytes.len() > self.index_capacity {
                let new_cap = i_bytes.len().next_power_of_two().max(INITIAL_INDEX_BYTES);
                self.index_buffer = create_dynamic_buffer(
                    &self.device,
                    "sim-render-index-buffer",
                    new_cap,
                    wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                );
                self.index_capacity = new_cap;
            }
            self.queue.write_buffer(&self.vertex_buffer, 0, v_bytes);
            self.queue.write_buffer(&self.index_buffer, 0, i_bytes);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim-render-frame-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sim-render-cel-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.render_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(clear_color[0]),
                            g: f64::from(clear_color[1]),
                            b: f64::from(clear_color[2]),
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if index_count > 0 && !v_bytes.is_empty() && !i_bytes.is_empty() {
                pass.set_pipeline(&self.pipeline);
                pass.set_vertex_buffer(0, self.vertex_buffer.slice(0..v_bytes.len() as u64));
                pass.set_index_buffer(
                    self.index_buffer.slice(0..i_bytes.len() as u64),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(0..index_count, 0, 0..1);
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.render_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.staging_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        // Synchronously map staging buffer and strip COPY_BYTES_PER_ROW_ALIGNMENT padding.
        let slice = self.staging_buffer.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|err| RenderError::Readback(format!("device poll failed: {err}")))?;

        rx.recv()
            .map_err(|err| RenderError::Readback(format!("map channel closed: {err}")))?
            .map_err(|err| RenderError::Readback(format!("staging buffer map failed: {err}")))?;

        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|err| RenderError::Readback(format!("get_mapped_range failed: {err}")))?;
            let padded_row = usize::try_from(self.padded_bytes_per_row)
                .map_err(|_| RenderError::Readback(String::from("padded row overflow")))?;
            let unpadded_row = usize::try_from(self.width.saturating_mul(4))
                .map_err(|_| RenderError::Readback(String::from("unpadded row overflow")))?;
            let rows = usize::try_from(self.height)
                .map_err(|_| RenderError::Readback(String::from("height overflow")))?;

            for y in 0..rows {
                let src_start = y * padded_row;
                let src_end = src_start + unpadded_row;
                let dst_start = y * unpadded_row;
                let dst_end = dst_start + unpadded_row;
                let Some(src_slice) = mapped.get(src_start..src_end) else {
                    return Err(RenderError::Readback(String::from(
                        "mapped staging buffer shorter than expected",
                    )));
                };
                let Some(dst_slice) = self.frame_rgba.get_mut(dst_start..dst_end) else {
                    return Err(RenderError::Readback(String::from(
                        "destination frame buffer shorter than expected",
                    )));
                };
                dst_slice.copy_from_slice(src_slice);
            }
        }

        self.staging_buffer.unmap();
        Ok(&self.frame_rgba)
    }
}

fn request_headless_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter, RenderError> {
    let primary = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    }));

    match primary {
        Ok(adapter) => Ok(adapter),
        Err(primary_err) => {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..wgpu::RequestAdapterOptions::default()
            }))
            .map_err(|fallback_err| RenderError::AdapterUnavailable {
                reason: format!("primary: {primary_err}; fallback: {fallback_err}"),
            })
        }
    }
}

fn create_dynamic_buffer(
    device: &wgpu::Device,
    label: &str,
    size_bytes: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let aligned_size = ((size_bytes.max(64) + 3) & !3) as u64;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned_size,
        usage,
        mapped_at_creation: false,
    })
}

/// Rounds `unpadded_bytes_per_row` up to a multiple of `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` (256).
#[must_use]
pub const fn align_to_copy_row(unpadded_bytes_per_row: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded_bytes_per_row.div_ceil(align) * align
}
