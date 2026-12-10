use crate::capture::config::HotkeyConfig;

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyAction {
    SaveReplay,
    SaveFullReplay,
    Screenshot,
    ToggleRecording,
    ToggleReplayBuffer,
}

/// Curated quick-cycle presets for customizable hotkeys in the Capture Settings UI.
pub const HOTKEY_PRESETS: &[&str] = &[
    "F9",
    "F10",
    "F8",
    "F7",
    "F6",
    "Shift+F9",
    "Ctrl+F9",
    "Alt+F9",
    "Alt+F10",
    "Alt+F7",
    "",
];

pub fn next_hotkey_preset(current: &str) -> String {
    if let Some(pos) = HOTKEY_PRESETS
        .iter()
        .position(|p| p.eq_ignore_ascii_case(current.trim()))
    {
        HOTKEY_PRESETS[(pos + 1) % HOTKEY_PRESETS.len()].to_string()
    } else {
        HOTKEY_PRESETS[0].to_string()
    }
}

/// Normalized shortcut descriptor (`modifiers` + `key_code`) parsed from user strings like `"F9"` or `"Shift+F9"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHotkey {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub key: String,
}

pub fn parse_hotkey_string(raw: &str) -> Option<ParsedHotkey> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut ctrl = false;
    let mut alt = false;
    let mut shift = false;
    let mut key = String::new();

    for part in trimmed.split('+').map(str::trim).filter(|s| !s.is_empty()) {
        match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => ctrl = true,
            "alt" => alt = true,
            "shift" => shift = true,
            other => key = other.to_ascii_uppercase(),
        }
    }

    if key.is_empty() {
        return None;
    }
    Some(ParsedHotkey {
        ctrl,
        alt,
        shift,
        key,
    })
}

/// Windows system-wide Global Hotkey + System Tray controller (100% Safe Rust via `global-hotkey` + `tray-icon`).
pub struct SystemHotkeyTrayBridge {
    #[cfg(target_os = "windows")]
    manager: Option<global_hotkey::GlobalHotKeyManager>,
    #[cfg(target_os = "windows")]
    registered: Vec<(u32, HotkeyAction, global_hotkey::hotkey::HotKey)>,
    #[cfg(target_os = "windows")]
    _tray: Option<tray_icon::TrayIcon>,
}

impl SystemHotkeyTrayBridge {
    pub fn new(hotkeys: &HotkeyConfig) -> Self {
        #[cfg(target_os = "windows")]
        {
            let mut bridge = Self {
                manager: global_hotkey::GlobalHotKeyManager::new().ok(),
                registered: Vec::new(),
                _tray: build_windows_tray_icon(),
            };
            bridge.rebind(hotkeys);
            bridge
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = hotkeys;
            Self {}
        }
    }

    pub fn rebind(&mut self, hotkeys: &HotkeyConfig) {
        #[cfg(target_os = "windows")]
        {
            let Some(manager) = self.manager.as_ref() else {
                return;
            };
            for (_, _, hk) in self.registered.drain(..) {
                let _ = manager.unregister(hk);
            }
            let pairs = [
                (&hotkeys.save_replay, HotkeyAction::SaveReplay),
                (&hotkeys.save_full_replay, HotkeyAction::SaveFullReplay),
                (&hotkeys.screenshot, HotkeyAction::Screenshot),
                (&hotkeys.toggle_recording, HotkeyAction::ToggleRecording),
                (&hotkeys.toggle_replay_buffer, HotkeyAction::ToggleReplayBuffer),
            ];
            for (raw, action) in pairs {
                if let Some(hk) = to_global_hotkey(raw) {
                    if manager.register(hk).is_ok() {
                        self.registered.push((hk.id(), action, hk));
                    }
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = hotkeys;
        }
    }

    /// Non-blocking poll called from GPUI's timer tick — zero latency, zero blocking.
    pub fn poll_actions(&self) -> Vec<HotkeyAction> {
        #[cfg(target_os = "windows")]
        {
            let mut actions = Vec::new();
            let rx = global_hotkey::GlobalHotKeyEvent::receiver();
            while let Ok(ev) = rx.try_recv() {
                if ev.state == global_hotkey::HotKeyState::Pressed {
                    if let Some((_, action, _)) = self.registered.iter().find(|(id, _, _)| *id == ev.id) {
                        actions.push(*action);
                    }
                }
            }
            actions
        }
        #[cfg(not(target_os = "windows"))]
        {
            Vec::new()
        }
    }
}

#[cfg(target_os = "windows")]
fn to_global_hotkey(raw: &str) -> Option<global_hotkey::hotkey::HotKey> {
    use global_hotkey::hotkey::{Code, HotKey, Modifiers};

    let parsed = parse_hotkey_string(raw)?;
    let mut mods = Modifiers::empty();
    if parsed.ctrl {
        mods |= Modifiers::CONTROL;
    }
    if parsed.alt {
        mods |= Modifiers::ALT;
    }
    if parsed.shift {
        mods |= Modifiers::SHIFT;
    }
    let code = match parsed.key.as_str() {
        "F1" => Code::F1,
        "F2" => Code::F2,
        "F3" => Code::F3,
        "F4" => Code::F4,
        "F5" => Code::F5,
        "F6" => Code::F6,
        "F7" => Code::F7,
        "F8" => Code::F8,
        "F9" => Code::F9,
        "F10" => Code::F10,
        "F11" => Code::F11,
        "F12" => Code::F12,
        "S" => Code::KeyS,
        "R" => Code::KeyR,
        "C" => Code::KeyC,
        "K" => Code::KeyK,
        _ => return None,
    };
    let opt_mods = if mods.is_empty() { None } else { Some(mods) };
    Some(HotKey::new(opt_mods, code))
}

#[cfg(target_os = "windows")]
fn build_windows_tray_icon() -> Option<tray_icon::TrayIcon> {
    // 16x16 Olive Studio (#5A6037) solid badge icon in RGBA (zero external file I/O).
    let mut rgba = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let border = x == 0 || x == 15 || y == 0 || y == 15;
            if border {
                rgba.extend_from_slice(&[0xC9, 0xA4, 0x5C, 0xFF]); // Brushed brass ring
            } else {
                rgba.extend_from_slice(&[0x5A, 0x60, 0x37, 0xFF]); // Olive studio core
            }
        }
    }
    let icon = tray_icon::Icon::from_rgba(rgba, 16, 16).ok()?;
    tray_icon::TrayIconBuilder::new()
        .with_tooltip("SKIVE Studio — Replay Buffer & Lossless Editor")
        .with_icon(icon)
        .build()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_hotkey_string() {
        let f9 = parse_hotkey_string("F9").unwrap();
        assert_eq!(f9.key, "F9");
        assert!(!f9.shift && !f9.ctrl && !f9.alt);

        let sf9 = parse_hotkey_string("Shift+F9").unwrap();
        assert_eq!(sf9.key, "F9");
        assert!(sf9.shift);

        assert!(parse_hotkey_string("").is_none());
    }
}
