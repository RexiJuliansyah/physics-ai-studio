//! End-to-end render cache checks for both batch exporters.
use std::{fs, path::Path, process::Command};
type TestResult = Result<(), Box<dyn std::error::Error>>;

fn check_resume(mode: &str, preset: &str, intro: &str, audio: bool) -> TestResult {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = std::env::temp_dir().join(format!("resume_{mode}_{audio}_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let bgm = dir.join("music.wav");
    let run = |frames: &str, resume: bool| -> Result<String, Box<dyn std::error::Error>> {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_sim-cli"));
        cmd.args([mode, "--config"])
            .arg(root.join("configs").join(preset))
            .arg("--out-dir")
            .arg(&dir)
            .args(["--max-ticks", "3", "--scene-frames", frames]);
        if audio {
            cmd.arg("--bgm").arg(&bgm);
        }
        if resume {
            cmd.arg("--resume");
        }
        let result = cmd.output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(String::from_utf8(result.stdout)?)
    };
    let clips = root.join("assets/voice_bank");
    if audio {
        fs::copy(clips.join("fight.wav"), &bgm)?;
    }
    run("3", false)?;
    if audio {
        fs::copy(clips.join("champion.wav"), &bgm)?;
    }
    let frames = if audio { "3" } else { "9" };
    let changed = run(frames, true)?;
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(dir.join(intro))
        .output()?;
    assert!(probe.status.success());
    assert_eq!(String::from_utf8(probe.stdout)?.trim(), frames);
    assert!(changed.contains(&format!("RENDERED {intro}")), "{changed}");
    let same = run(frames, true)?;
    assert!(same.contains("rendered=0"), "{same}");
    fs::remove_dir_all(dir)?;
    Ok(())
}
#[test]
fn hardening_tournament_scene_duration() -> TestResult {
    check_resume(
        "tournament",
        "season2_tournament.json",
        "00_intro_bracket.mp4",
        false,
    )
}
#[test]
fn hardening_raid_scene_duration() -> TestResult {
    check_resume("raid", "season2_boss_raid.json", "00_raid_intro.mp4", false)
}
#[test]
fn hardening_bgm_changes_in_place() -> TestResult {
    check_resume(
        "tournament",
        "season2_tournament.json",
        "00_intro_bracket.mp4",
        true,
    )
}

#[test]
fn hardening_shorts_resume_reuses_and_invalidates_on_change() -> TestResult {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = std::env::temp_dir().join(format!("resume_shorts_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let run = |hook: &str, resume: bool| -> Result<String, Box<dyn std::error::Error>> {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_sim-cli"));
        cmd.args(["tournament", "--config"])
            .arg(root.join("configs/season2_tournament.json"))
            .arg("--out-dir")
            .arg(&dir)
            .args([
                "--max-ticks",
                "3",
                "--scene-frames",
                "3",
                "--export-shorts",
                "--shorts-hook-callout",
                hook,
            ]);
        if resume {
            cmd.arg("--resume");
        }
        let result = cmd.output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(String::from_utf8(result.stdout)?)
    };

    let first = run("HOOK A", false)?;
    assert!(first.contains("RENDERED shorts/"), "{first}");

    // Identical inputs reuse both 16:9 segments and all 9:16 Shorts.
    let reused = run("HOOK A", true)?;
    assert!(reused.contains("rendered=0"), "{reused}");
    assert!(reused.contains("SKIP (resume) shorts/"), "{reused}");
    assert!(!reused.contains("RENDERED shorts/"), "{reused}");

    // Changing a Shorts-only option re-renders Shorts while keeping 16:9 segments cached.
    let invalidated = run("HOOK B", true)?;
    assert!(invalidated.contains("rendered=0"), "{invalidated}");
    assert!(invalidated.contains("RENDERED shorts/"), "{invalidated}");
    assert!(
        !invalidated.contains("SKIP (resume) shorts/"),
        "{invalidated}"
    );

    // Confirm the re-rendered Short is a valid 1080x1920 MP4 via ffprobe.
    let short_mp4 = fs::read_dir(dir.join("shorts"))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|e| e == "mp4"))
        .ok_or("missing rendered short mp4")?;
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
        ])
        .arg(&short_mp4)
        .output()?;
    assert!(probe.status.success());
    assert_eq!(String::from_utf8(probe.stdout)?.trim(), "1080,1920");

    // Re-running with the updated Shorts input reuses everything again.
    let reused_updated = run("HOOK B", true)?;
    assert!(reused_updated.contains("rendered=0"), "{reused_updated}");
    assert!(
        reused_updated.contains("SKIP (resume) shorts/"),
        "{reused_updated}"
    );
    assert!(
        !reused_updated.contains("RENDERED shorts/"),
        "{reused_updated}"
    );

    fs::remove_dir_all(dir)?;
    Ok(())
}
