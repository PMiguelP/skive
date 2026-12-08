fn main() {
    println!("cargo:rerun-if-changed=assets/skive.ico");

    #[cfg(target_os = "windows")]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/skive.ico");
        res.set("ProductName", "SKIVE Video Editor");
        res.set("FileDescription", "SKIVE — Fast 120Hz Lossless & GPU Video Editor");
        res.set("CompanyName", "SKIVE Open Source (PMiguelP)");
        res.set("LegalCopyright", "Copyright (c) 2026 Miguel Pereira (MIT License)");
        res.set("OriginalFilename", "skive.exe");
        res.compile().expect("Failed to embed Windows resources");
    }
}
