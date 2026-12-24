//! Input fingerprints for independently resumable batch render segments.
use crate::tournament::{probe_resumable_mp4, write_file_atomic};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sim_render::{AspectRatio, RenderConfig};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader, ErrorKind},
    path::{Path, PathBuf},
};

/// Bump when changing renderer defaults, encoders, embedded artwork or fingerprint semantics.
const RENDER_SCHEMA: u32 = 2;

pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut encoded = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        let _ = write!(encoded, "{byte:02x}");
    }
    encoded
}

fn digest(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn file_digest(path: &Path) -> Result<String> {
    let file =
        File::open(path).with_context(|| format!("opening render asset {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut reader = BufReader::new(file);
    loop {
        let bytes = reader.fill_buf()?;
        let n = bytes.len();
        if n == 0 {
            break;
        }
        hash.update(bytes);
        reader.consume(n);
    }
    Ok(hex(&hash.finalize()))
}

// The engine selects some clips from combat events. Hash the flat WAV bank once, in name order.
fn bank_digest(dir: &Path) -> Result<String> {
    let mut clips = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
            && path.is_file()
        {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .context("invalid voice clip name")?;
            clips.insert(name.to_owned(), file_digest(&path)?);
        }
    }
    Ok(digest(&serde_json::to_vec(&clips)?))
}

pub(crate) struct RenderCache {
    directory: PathBuf,
    common: String,
    // Hold the directory lock across metadata checks, rendering and publication.
    _lock: File,
}

impl RenderCache {
    pub(crate) fn open(
        out: &Path,
        config_and_results: &Value,
        bgm: Option<&Path>,
        bank: Option<&Path>,
        gains: [f32; 2],
    ) -> Result<Self> {
        let directory = out.join(".render-cache");
        fs::create_dir_all(&directory)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(directory.join("export.lock"))?;
        lock.try_lock()
            .with_context(|| format!("locking export directory {}", out.display()))?;
        let common = digest(&serde_json::to_vec(&json!({
            "config_and_results": config_and_results,
            "bgm": bgm.map(file_digest).transpose()?,
            "voice_bank": bank.map(bank_digest).transpose()?,
            "bgm_db": gains[0], "announcer_db": gains[1]
        }))?);
        Ok(Self {
            directory,
            common,
            _lock: lock,
        })
    }

    pub(crate) fn segment(
        &self,
        filename: &str,
        aspect: AspectRatio,
        bgm_start_secs: f32,
        options: &Value,
    ) -> Result<SegmentRenderFingerprint> {
        let config = RenderConfig::new(aspect);
        let (width, height) = config.dimensions();
        let id = format!("{width}x{height}-{filename}");
        let input = json!({
            "schema": RENDER_SCHEMA,
            "run": self.common,
            "segment": id,
            "fps": config.fps,
            "width": width,
            "height": height,
            "theme": "colosseum",
            "bgm_start_secs": bgm_start_secs,
            "options": options
        });
        Ok(SegmentRenderFingerprint {
            metadata: self.directory.join(format!("{id}.sha256")),
            hash: digest(&serde_json::to_vec(&input)?),
        })
    }
}

pub(crate) struct SegmentRenderFingerprint {
    metadata: PathBuf,
    hash: String,
}

impl SegmentRenderFingerprint {
    pub(crate) fn reusable(&self, mp4: &Path) -> Result<Option<f64>> {
        match fs::read(&self.metadata) {
            Ok(bytes) if bytes == self.hash.as_bytes() => probe_resumable_mp4(mp4),
            Ok(_) => Ok(None),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    // Remove the old claim before replacing the MP4. A crash between the two publications
    // leaves a cache miss, even when the next run requests the original fingerprint.
    pub(crate) fn publish(&self, temporary: &Path, mp4: &Path) -> Result<()> {
        match fs::remove_file(&self.metadata) {
            Ok(()) => (),
            Err(e) if e.kind() == ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        crate::tournament::replace_file_atomic(temporary, mp4)?;
        write_file_atomic(&self.metadata, self.hash.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_schema_version_is_v2_for_bt709_sar_and_shorts_margins() {
        assert_eq!(
            RENDER_SCHEMA, 2,
            "RENDER_SCHEMA must be bumped to 2 after BT.709/SAR & 9:16 margin standardization"
        );
    }
}
