"""Tests for the source fixes applied to the pinned Windows Cork archive."""

import pathlib
import subprocess
import tempfile
import unittest

PATCH_SCRIPT = pathlib.Path(
    __file__).parents[1] / "cmake" / "apply_windows_msvc_patch.cmake"
TOPOLOGY_SOURCE = """struct TopoTri { unsigned ref; };
void print_triangle(TopoTri* t) {
    cout << " " << t << ": " << *t << endl;
}
"""
INTERSECTION_SOURCE = """void quantizeVerts() {
    if (!mesh)
        return;
    size_t N = mesh->verts.size();
    for (Vptr v = verts.getFirst(); v != NULL; v = verts.getNext(v))
    {
#ifdef _WIN32
    Vec3d raw = mesh->verts[v->ref].pos;
#else
    Vec3d raw = TopoCache::mesh->verts[v->ref].pos;
#endif
    }
}
"""


class CorkWindowsMsvcPatchTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cork msvc patch ")
        self.addCleanup(self.temp.cleanup)
        self.source = pathlib.Path(self.temp.name)
        mesh_dir = self.source / "cork" / "mesh"
        mesh_dir.mkdir(parents=True)
        self.topology = mesh_dir / "mesh.topoCache.tpp"
        self.intersection = mesh_dir / "mesh.isct.tpp"
        self.topology.write_bytes(
            TOPOLOGY_SOURCE.replace("\n", "\r\n").encode())
        self.intersection.write_bytes(
            INTERSECTION_SOURCE.replace("\n", "\r\n").encode())

    def apply(self, verify_only=False):
        command = ["cmake", f"-DSOURCE_DIR={self.source}"]
        if verify_only:
            command.append("-DVERIFY_ONLY=ON")
        return subprocess.run(command + ["-P", str(PATCH_SCRIPT)],
                              capture_output=True,
                              text=True,
                              check=False)

    def test_applies_and_verifies_source_fixes(self):
        result = self.apply()
        self.assertEqual(result.returncode, 0, result.stderr)
        topology = self.topology.read_text()
        intersection = self.intersection.read_text()
        self.assertIn('cout << " " << t << ": ref(" << t->ref << ")" << endl;',
                      topology)
        self.assertIn("if (!TopoCache::mesh)", intersection)
        self.assertIn("size_t N = TopoCache::mesh->verts.size();", intersection)
        self.assertIn(
            "for (Vptr v = TopoCache::verts.getFirst(); v != NULL; "
            "v = TopoCache::verts.getNext(v))", intersection)
        self.assertIn("Vec3d raw = TopoCache::mesh->verts[v->ref].pos;",
                      intersection)
        self.assertEqual(
            intersection.count(
                "Vec3d raw = TopoCache::mesh->verts[v->ref].pos;"), 2)
        self.assertEqual(self.apply(verify_only=True).returncode, 0)

    def test_reapplication_does_not_rewrite_sources(self):
        self.assertEqual(self.apply().returncode, 0)
        before = [(path.read_bytes(), path.stat().st_mtime_ns)
                  for path in (self.topology, self.intersection)]
        result = self.apply()
        self.assertEqual(result.returncode, 0, result.stderr)
        after = [(path.read_bytes(), path.stat().st_mtime_ns)
                 for path in (self.topology, self.intersection)]
        self.assertEqual(before, after)

    def test_verify_only_rejects_unpatched_source(self):
        result = self.apply(verify_only=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not fully patched", result.stderr)

    def test_partial_source_state_fails_without_more_mutation(self):
        self.assertEqual(self.apply().returncode, 0)
        self.intersection.write_bytes(INTERSECTION_SOURCE.encode())
        before = self.topology.read_bytes(), self.intersection.read_bytes()
        result = self.apply()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("partially patched", result.stderr)
        self.assertEqual(
            (self.topology.read_bytes(), self.intersection.read_bytes()),
            before)

    def test_source_drift_fails_before_mutation(self):
        self.topology.write_text("unexpected source\n")
        before = self.intersection.read_bytes()
        result = self.apply()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("modified or ambiguous", result.stderr)
        self.assertEqual(self.intersection.read_bytes(), before)

    def test_missing_source_directory_fails(self):
        result = subprocess.run([
            "cmake", "-DSOURCE_DIR=/missing/cork/source", "-P",
            str(PATCH_SCRIPT)
        ],
                                capture_output=True,
                                text=True,
                                check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existing SOURCE_DIR", result.stderr)


if __name__ == "__main__":
    unittest.main()
