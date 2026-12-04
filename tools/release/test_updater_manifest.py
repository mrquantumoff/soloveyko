import unittest

from updater_manifest import manifest, platform_key


class PlatformKeyTest(unittest.TestCase):
    def test_flavors_get_distinct_variants(self):
        self.assertEqual(platform_key("Soloveyko_0.1.0_amd64-webgpu.AppImage"), "linux-x86_64-appimage")
        self.assertEqual(platform_key("Soloveyko_0.1.0_amd64-cuda.deb"), "linux-x86_64-cudadeb")
        self.assertEqual(platform_key("Soloveyko-0.1.0-1.x86_64-cuda.rpm"), "linux-x86_64-cudarpm")
        self.assertEqual(platform_key("Soloveyko_0.1.0_x64-setup-directml.exe"), "windows-x86_64-nsis")
        self.assertEqual(platform_key("Soloveyko_0.1.0_x64-setup-cuda.exe"), "windows-x86_64-cudansis")
        self.assertEqual(platform_key("Soloveyko_aarch64-coreml.app.tar.gz"), "darwin-aarch64-app")

    def test_skips_files_the_updater_cannot_install(self):
        self.assertIsNone(platform_key("Soloveyko_0.1.0_aarch64-coreml.dmg"))
        self.assertIsNone(platform_key("latest.json"))

    def test_manifest_points_at_the_release(self):
        m = manifest("v0.1.0", "https://github.com/o/r/releases/download/v0.1.0/", {"S_0.1.0_amd64-cuda.deb": "sig\n"})
        self.assertEqual(m["version"], "0.1.0")
        self.assertEqual(
            m["platforms"],
            {"linux-x86_64-cudadeb": {"signature": "sig", "url": "https://github.com/o/r/releases/download/v0.1.0/S_0.1.0_amd64-cuda.deb"}},
        )

    def test_rejects_two_installers_for_one_variant(self):
        with self.assertRaises(SystemExit):
            manifest("0.1.0", "https://x", {"a_amd64-webgpu.deb": "1", "b_amd64-webgpu.deb": "2"})


if __name__ == "__main__":
    unittest.main()
