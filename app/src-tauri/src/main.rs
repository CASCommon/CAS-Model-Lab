// No console window behind the app in release builds on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;

use backend::{Backend, Connection};
use tauri::{Manager, RunEvent, State, Theme, WebviewUrl, WebviewWindowBuilder, window::Color};

/// Options for WebView2 on Windows. The first three are what Tauri passes by default.
///
/// The last one is ours. Chromium's Local Network Access check blocks requests to 127.0.0.1 from pages that don't
/// come from a network address, and this interface is such a page. WebView2 doesn't use the check at the moment, but
/// that is Microsoft's default to change, and the app would then lose its backend.
const BROWSER_OPTIONS: &str =
    "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection,LocalNetworkAccessChecks";

/// The interface asks for this first. It waits until the backend is ready or has failed.
#[tauri::command]
async fn backend(state: State<'_, Backend>) -> Result<Connection, String> {
    let backend = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || backend.wait())
        .await
        .map_err(|error| error.to_string())?
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![backend])
        .setup(|app| {
            app.manage(Backend::start(app.path().app_local_data_dir()?));
            if let Err(error) = open_window(app) {
                // Returning the error would make Tauri panic, and a program without a console does that silently.
                app.state::<Backend>().stop();
                show_error(&error);
                std::process::exit(1);
            }
            Ok(())
        })
        .build(tauri::generate_context!());
    let app = match app {
        Ok(app) => app,
        Err(error) => return show_error(&error),
    };

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            handle.state::<Backend>().stop();
        }
    });
}

/// WebView2 ignores its own variable for extra options as soon as a program sets options itself. It is the official
/// way to help with graphics drivers that leave the window empty (--disable-gpu), so it is passed on here.
fn browser_options() -> String {
    let extra = std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS").unwrap_or_default();
    format!("{BROWSER_OPTIONS} {extra}").trim_end().to_owned()
}

fn open_window(app: &tauri::App) -> tauri::Result<()> {
    let mut window = WebviewWindowBuilder::new(app, "main", WebviewUrl::default())
        .title("CAS Model Lab")
        .inner_size(1380.0, 880.0)
        .min_inner_size(760.0, 560.0)
        .theme(Some(Theme::Dark))
        .background_color(Color(17, 13, 22, 255)) // the page's own ground, so it never flashes white
        .additional_browser_args(&browser_options())
        // The interface ignores dropped files itself, so Tauri's own handling of them isn't needed.
        .disable_drag_drop_handler()
        // Only the app's own pages, so that nothing else can ever run with this window's access.
        .on_navigation(|url| matches!(url.host_str(), Some("tauri.localhost" | "localhost")));
    // The window's cache would otherwise go into the Windows profile, where a portable program leaves nothing.
    if let Some(data) = backend::portable_data() {
        window = window.data_directory(data.join("window"));
    }
    window.build()?;
    Ok(())
}

/// Without this, a failure before the window exists would look as if nothing had happened.
fn show_error(error: &tauri::Error) {
    message_box(&format!(
        "CAS Model Lab could not open its window.\n\n{error}\n\nThe window needs the Microsoft Edge WebView2 Runtime. Windows 11 includes it, and Microsoft offers it at developer.microsoft.com/microsoft-edge/webview2"
    ));
}

#[cfg(windows)]
fn message_box(text: &str) {
    use std::{ffi::c_void, iter::once, ptr::null_mut};
    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(owner: *mut c_void, text: *const u16, caption: *const u16, kind: u32)
        -> i32;
    }
    const MB_ICONERROR: u32 = 0x10;
    let wide = |s: &str| s.encode_utf16().chain(once(0)).collect::<Vec<u16>>();
    let (text, caption) = (wide(text), wide("CAS Model Lab"));
    // SAFETY: both strings end in a zero and outlive the call.
    unsafe { MessageBoxW(null_mut(), text.as_ptr(), caption.as_ptr(), MB_ICONERROR) };
}

#[cfg(not(windows))]
fn message_box(text: &str) {
    eprintln!("{text}");
}
