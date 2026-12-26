//! Gives the Windows executable its icon and version. GPUI brings the application manifest, and shows
//! icon 1 in the title bar and the taskbar.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=icons/icon.ico");
    #[cfg(windows)]
    windows_resource();
}

#[cfg(windows)]
fn windows_resource() {
    use std::env::var;

    let icon = std::path::Path::new(&var("CARGO_MANIFEST_DIR").unwrap()).join("icons/icon.ico");
    let icon = icon.display().to_string().replace('\\', "/");
    let version = var("CARGO_PKG_VERSION").unwrap();
    let numbers = ["MAJOR", "MINOR", "PATCH"].map(|part| var(format!("CARGO_PKG_VERSION_{part}")).unwrap()).join(",");
    let resource = format!(
        r#"#include <winver.h>
1 ICON "{icon}"
VS_VERSION_INFO VERSIONINFO
FILEVERSION {numbers},0
PRODUCTVERSION {numbers},0
FILEOS VOS_NT_WINDOWS32
FILETYPE VFT_APP
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "FileDescription", "Soloveyko"
      VALUE "FileVersion", "{version}"
      VALUE "InternalName", "soloveyko"
      VALUE "OriginalFilename", "soloveyko.exe"
      VALUE "ProductName", "Soloveyko"
      VALUE "ProductVersion", "{version}"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x0409, 0x04B0
  END
END
"#
    );
    let path = std::path::Path::new(&var("OUT_DIR").unwrap()).join("soloveyko.rc");
    std::fs::write(&path, resource).unwrap();
    embed_resource::compile(&path, embed_resource::NONE).manifest_optional().unwrap();
}
