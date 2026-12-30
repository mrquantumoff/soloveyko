//! Icons and the logo, embedded in the binary.

use std::borrow::Cow;

use gpui_kit::assets::{Assets, icon_assets};
use gpui_kit::{AssetSource, Result, SharedString};

icon_assets!(ExtraIcons, [
    ArrowLeftRight, AudioLines, Captions, Download, FileMusic, FileOutput, Link, ListMusic, Merge, MicVocal, Music, PenLine, Pencil, Pointer, Save,
    SeparatorHorizontal, Sparkles, SpellCheck, Split, Trash, Upload, UsersRound, ZoomIn, ZoomOut,
]);

const LOGO: &[u8] = include_bytes!("../icons/icon.svg");
pub const LOGO_PATH: &str = "logo.svg";

pub struct AppAssets;

impl AssetSource for AppAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if path == LOGO_PATH {
            return Ok(Some(Cow::Borrowed(LOGO)));
        }
        match ExtraIcons.load(path)? {
            Some(icon) => Ok(Some(icon)),
            None => Assets.load(path),
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut paths = Assets.list(path)?;
        paths.extend(ExtraIcons.list(path)?);
        Ok(paths)
    }
}
