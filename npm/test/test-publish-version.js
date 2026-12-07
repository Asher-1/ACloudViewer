// Exercise the actual publish workflow with offline registry/release responses.
// Runs on the Ubuntu publish runner (Bash and jq required).
// Large asset lists must retain stable/dev decisions without shell SIGPIPE.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const root = path.resolve(__dirname, "../..");
const workflow = fs.readFileSync(path.join(root, ".github/workflows/npm-publish.yml"), "utf8");
const section = workflow.split("      - name: Resolve version and publish mode\n")[1];
assert.ok(section, "publish decision step exists");
const lines = section.split("\n");
const start = lines.findIndex((line) => line === "        run: |");
assert.ok(start >= 0, "decision step has a shell body");
const body = [];
for (const line of lines.slice(start + 1)) {
  if (line.trim() && !line.startsWith("          ")) break;
  body.push(line.slice(10));
}
const script = body.join("\n").replaceAll("${{ github.event_name }}", "push")
  .replaceAll("/tmp/pinned.json", '"$TEST_PINNED"');
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "acv-publish-test-"));
try {
  fs.writeFileSync(path.join(scratch, "npm"), `#!/bin/bash
case "$1" in
  --version) echo 11.5.1 ;;
  view) if [[ "$2" == *@next ]]; then echo "$TEST_NEXT"; else echo "$TEST_REG"; fi ;;
  version) exit 0 ;;
  *) exit 90 ;;
esac
`, { mode: 0o755 });
  fs.writeFileSync(path.join(scratch, "curl"), `#!/bin/bash
for url do :; done
case "$url" in
  */tags/main-devel) cat "$TEST_RELEASE" ;;
  */tags/v3.9.5) printf '{"assets":[{"browser_download_url":"fixture"}]}' > "$TEST_PINNED"; printf 200 ;;
  *) exit 91 ;;
esac
`, { mode: 0o755 });
  const release = {
    name: "rolling .dmg", updated_at: "2026-12-06T23:54:30Z",
    assets: ["ACloudViewer-3.9.5-linux.run", "ACloudViewer-3.9.5-win.exe", "ACloudViewer-3.9.5-mac.dmg",
      ...Array.from({ length: 3000 }, (_, i) => `cloudviewer-wheel-${i}.whl`)]
      .map((name) => ({ name, updated_at: "2000-01-01T00:00:00Z" })),
  };
  const dev = "3.9.5-dev.20261206235430";
  function run(label, data, settings, expected, success = true) {
    const response = path.join(scratch, "release.json");
    const output = path.join(scratch, "github-env");
    fs.writeFileSync(response, typeof data === "string" ? data : JSON.stringify(data, null, 2));
    fs.writeFileSync(output, "");
    const result = spawnSync("bash", ["-euo", "pipefail", "-c", script], {
      cwd: root, encoding: "utf8", env: { ...process.env,
        PATH: `${scratch}:${process.env.PATH}`, GITHUB_ENV: output, GH_TOKEN: "offline",
        GITHUB_REF_TYPE: "branch", DISPATCH_VERSION: "", DISPATCH_UNPUBLISH: "",
        TEST_RELEASE: response, TEST_PINNED: path.join(scratch, "pinned.json"), TEST_REG: "3.9.5", TEST_NEXT: "old", ...settings },
    });
    assert.equal(result.status === 0, success, `${label}\n${result.stdout}\n${result.stderr}`);
    const values = Object.fromEntries(fs.readFileSync(output, "utf8").trim().split("\n")
      .map((line) => { const n = line.indexOf("="); return [line.slice(0, n), line.slice(n + 1)]; }));
    for (const [key, value] of Object.entries(expected)) assert.equal(values[key], value, `${label}: ${key}`);
    console.log(`PASS ${label}`);
  }
  run("large complete wave", release, {}, { STABLE_ACTION: "none", DEV_VERSION: dev, SKIP: "false" });
  run("same wave is idempotent", release, { TEST_NEXT: dev }, { DEV_VERSION: "", SKIP: "true" });
  run("incomplete wave ignores release title", { ...release, assets: release.assets.filter((a) => !a.name.endsWith(".dmg")) }, {}, { DEV_VERSION: "", SKIP: "true" });
  run("registry behind pinned release", release, { TEST_REG: "3.9.4" }, { STABLE_ACTION: "publish" });
  run("registry ahead retags stable", release, { TEST_REG: "3.9.6" }, { STABLE_ACTION: "tagback" });
  run("tag reads a large release", release, { GITHUB_REF_TYPE: "tag", GITHUB_REF: "refs/tags/npm-v3.9.5" }, { MODE: "tag", VERSION: "3.9.5" });
  run("malformed release fails closed", "invalid JSON", {}, {}, false);
} finally {
  fs.rmSync(scratch, { recursive: true, force: true });
}
