//! The app's colours and type, for dark and light. Views name a role from here, never a raw colour.

use std::borrow::Cow;

use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::{App, Global, Hsla, WindowAppearance, px, rgba};

/// The bundled Inter, under a name of its own so an installed Inter with other hinting never replaces it.
pub const FONT: &str = "Soloveyko Inter";
const MONO_FONTS: [&str; 8] =
    ["JetBrains Mono", "SF Mono", "Menlo", "Cascadia Mono", "Consolas", "DejaVu Sans Mono", "Noto Sans Mono", "Liberation Mono"];

macro_rules! palette {
    ($($(#[$doc:meta])* $field:ident: $dark:literal, $light:literal;)*) => {
        #[derive(Debug, Clone, Copy)]
        pub struct Palette {
            $($(#[$doc])* pub $field: Hsla,)*
        }

        impl Palette {
            fn dark() -> Self {
                Palette { $($field: rgba($dark).into(),)* }
            }

            fn light() -> Self {
                Palette { $($field: rgba($light).into(),)* }
            }
        }
    };
}

palette! {
    // Slate surfaces, from back to front.
    bg: 0x0f172aff, 0xf8fafcff;
    raised: 0x131d33ff, 0xffffffff;
    sunken: 0x0b1222ff, 0xf1f5f9ff;
    card: 0x1e293bff, 0xffffffff;
    hover: 0x94a3b814, 0x0f172a0d;
    active: 0x94a3b829, 0x0f172a17;
    border: 0x94a3b81f, 0x0f172a14;
    border_strong: 0x94a3b83d, 0x0f172a29;
    text: 0xf8fafcff, 0x0f172aff;
    muted: 0x94a3b8ff, 0x475569ff;
    faint: 0x8794a8ff, 0x64748bff;

    /// The logo's coral. Primary actions are plain ink instead.
    accent: 0xff6b6bff, 0xcf3a3fff;
    accent_text: 0xff8a8aff, 0xb8323aff;
    accent_contrast: 0x1a0b0dff, 0xffffffff;
    accent_soft: 0xff6b6b24, 0xe5484d1a;
    accent_strong: 0xff6b6b57, 0xe5484d42;
    primary: 0xf8fafcff, 0x0f172aff;
    primary_hover: 0xe2e8f0ff, 0x1e293bff;
    primary_text: 0x0f172aff, 0xf8fafcff;
    danger: 0xdc2626ff, 0xb91c1cff;
    danger_text: 0xf87171ff, 0xb91c1cff;
    danger_soft: 0xef444429, 0xb91c1c1a;
    warn: 0xf59e0bff, 0xb45309ff;
    warn_soft: 0xf59e0b29, 0xf59e0b2e;
    ok: 0x10b981ff, 0x047857ff;
    ok_soft: 0x10b98129, 0x10b98129;
    info: 0x38bdf8ff, 0x0369a1ff;
    info_soft: 0x38bdf829, 0x38bdf829;
    overlay: 0x02061799, 0x0f172a59;

    tl_bg: 0x0b1222ff, 0xffffffff;
    tl_ruler: 0x0f172aff, 0xf8fafcff;
    tl_tick: 0x334155ff, 0xcbd5e1ff;
    tl_wave: 0x94a3b838, 0x64748b38;
    tl_wave_played: 0xcbd5e199, 0x3341558c;
    tl_word: 0x1e293bff, 0xe2e8f0ff;
    tl_word_active: 0x2a3850ff, 0xcbd5e1ff;
    tl_word_low: 0x47361aff, 0xfde3b0ff;
    tl_word_bad: 0x5b1f2eff, 0xfbc4cfff;
    tl_word_handle: 0xf8fafc38, 0x0f172a38;
    tl_word_handle_selected: 0x0f172a73, 0x0f172a73;
    tl_word_edge: 0x64748bff, 0x7d8ca2ff;
    tl_select_band: 0xff6b6b0f, 0xe5484d0d;
    tl_line: 0x94a3b817, 0x0f172a0d;
    tl_line_selected: 0xff6b6b4d, 0xe5484d38;
    playhead: 0xf8fafcff, 0x0f172aff;

    k_sung: 0xffffffff, 0x0f172aff;
    k_unsung: 0xffffff66, 0x0f172a80;
    k_bg_sung: 0xffffffd9, 0x0f172ad9;
}

impl Global for Palette {}

pub fn palette(cx: &App) -> Palette {
    *cx.global::<Palette>()
}

pub fn init(cx: &mut App) {
    let fonts: [&'static [u8]; 5] = [
        include_bytes!("../assets/fonts/Inter-Regular.ttf"),
        include_bytes!("../assets/fonts/Inter-Medium.ttf"),
        include_bytes!("../assets/fonts/Inter-SemiBold.ttf"),
        include_bytes!("../assets/fonts/Inter-Bold.ttf"),
        include_bytes!("../assets/fonts/Inter-ExtraBold.ttf"),
    ];
    if let Err(e) = cx.text_system().add_fonts(fonts.map(Cow::Borrowed).to_vec()) {
        eprintln!("couldn't load the app's fonts: {e:#}");
    }
    apply(cx.window_appearance(), cx);
    // The driver's `appearance` command only changes the Kit's own theme.
    #[cfg(feature = "driver")]
    cx.observe_global::<Theme>(|cx| {
        let dark = Theme::global(cx).mode.is_dark();
        if dark != (palette(cx).bg == Palette::dark().bg) {
            apply(if dark { WindowAppearance::Dark } else { WindowAppearance::Light }, cx);
        }
    })
    .detach();
}

/// Takes on the desktop's light or dark appearance.
pub fn apply(appearance: WindowAppearance, cx: &mut App) {
    let mode = ThemeMode::from(appearance);
    let p = if mode.is_dark() { Palette::dark() } else { Palette::light() };
    cx.set_global(p);
    Theme::change(mode, None, cx);
    let installed = cx.text_system().all_font_names();
    let mono = MONO_FONTS.into_iter().find(|f| installed.iter().any(|i| i == f)).unwrap_or(FONT);
    Theme::update(cx, |theme| {
        theme.font_family = FONT.into();
        theme.mono_font_family = mono.into();
        // The size of a rem: the Kit sets its controls in 0.875 of it, 13 px like the rest of the app.
        theme.font_size = px(15.0);
        theme.mono_font_size = px(12.0);
        theme.radius = px(8.0);
        theme.radius_lg = px(18.0);
        // There is no title bar of ours to leave uncovered.
        theme.sheet.margin_top = px(0.0);
        let c = &mut theme.colors;
        c.background = p.bg;
        c.foreground = p.text;
        c.muted = p.sunken;
        c.muted_foreground = p.muted;
        c.border = p.border;
        c.input = p.border_strong;
        c.ring = p.accent;
        c.caret = p.text;
        c.selection = p.accent_strong;
        c.accent = p.active;
        c.accent_foreground = p.text;
        c.popover = p.raised;
        c.popover_foreground = p.text;
        c.overlay = p.overlay;
        c.window_border = p.border_strong;
        c.primary = p.primary;
        c.primary_hover = p.primary_hover;
        c.primary_active = p.primary_hover;
        c.primary_foreground = p.primary_text;
        c.button_primary = p.primary;
        c.button_primary_hover = p.primary_hover;
        c.button_primary_active = p.primary_hover;
        c.button_primary_foreground = p.primary_text;
        for (base, hover, active) in [
            (&mut c.button, &mut c.button_hover, &mut c.button_active),
            (&mut c.button_secondary, &mut c.button_secondary_hover, &mut c.button_secondary_active),
            (&mut c.secondary, &mut c.secondary_hover, &mut c.secondary_active),
        ] {
            *base = p.hover;
            *hover = p.active;
            *active = p.active;
        }
        c.button_foreground = p.text;
        c.button_secondary_foreground = p.text;
        c.secondary_foreground = p.text;
        c.danger = p.danger;
        c.danger_foreground = rgba(0xffffffff).into();
        c.button_danger = p.danger;
        c.button_danger_foreground = rgba(0xffffffff).into();
        c.list = p.raised;
        c.list_hover = p.hover;
        c.list_active = p.accent_soft;
        c.list_active_border = p.accent;
        c.progress_bar = p.accent;
        c.slider_bar = p.accent;
        c.slider_thumb = p.primary;
        c.scrollbar = p.bg.opacity(0.0);
        c.scrollbar_thumb = p.border_strong;
        c.scrollbar_thumb_hover = p.faint;
        c.link = p.accent_text;
        c.link_hover = p.accent_text;
        c.link_active = p.accent_text;
        c.title_bar = p.raised;
        c.title_bar_border = p.border;
        c.status_bar = p.raised;
        c.status_bar_border = p.border;
        c.warning = p.warn;
        c.success = p.ok;
        c.info = p.info;
    });
    cx.refresh_windows();
}
