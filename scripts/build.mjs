// Split build: small index.html shell (with loading hint) + hashed
// JS/CSS assets under dist/assets/. Rapier WASM (dynamic import in
// client code) lands in its own chunk, loaded after first paint, so
// the garage screen shows without downloading the physics engine.
// Hashed assets get immutable caching in nginx; index.html no-cache.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const buildDir = join(root, ".build");
const distDir = join(root, "dist");
const assetsDir = join(distDir, "assets");
rmSync(distDir, { recursive: true, force: true });
mkdirSync(buildDir, { recursive: true });
mkdirSync(assetsDir, { recursive: true });

// 1. Tailwind v4 CSS -> hashed asset file.
const cssOut = join(buildDir, "theme.compiled.css");
execFileSync(
  join(root, "node_modules", ".bin", "tailwindcss"),
  ["-i", join(root, "client/src/theme.css"), "-o", cssOut, "--minify"],
  { stdio: "inherit" },
);
const css = readFileSync(cssOut, "utf8");
const cssHash = createHash("sha256").update(css).digest("hex").slice(0, 8);
const cssName = `theme-${cssHash}.css`;
writeFileSync(join(assetsDir, cssName), css);

// 2. Bundle with code splitting (ESM). Dynamic imports (Rapier) become
//    separate chunks fetched on demand.
const result = await esbuild.build({
  entryPoints: [join(root, "client/src/main.tsx")],
  bundle: true,
  splitting: true,
  minify: true,
  format: "esm",
  platform: "browser",
  target: ["es2022"],
  jsx: "automatic",
  charset: "utf8",
  outdir: assetsDir,
  entryNames: "[name]-[hash]",
  chunkNames: "chunk-[hash]",
  metafile: true,
  define: { "process.env.NODE_ENV": '"production"' },
  alias: {
    "@hatch/space-sdk/client": join(root, "stubs/space-sdk-client.ts"),
    "@hatch/space-sdk/fields": join(root, "stubs/space-sdk-fields.ts"),
  },
  plugins: [
    {
      name: "inline-css-stub",
      setup(b) {
        b.onResolve({ filter: /\.css$/ }, () => ({ path: "css", namespace: "stub" }));
        b.onLoad({ filter: /.*/, namespace: "stub" }, () => ({ contents: "", loader: "js" }));
        b.onLoad({ filter: /\.tsx?$/ }, (args) => {
          const src = readFileSync(args.path, "utf8");
          if (!src.includes('"macro"')) return undefined;
          return {
            contents: src.replace(/\s+with\s*\{\s*type:\s*"macro"\s*\}/g, ""),
            loader: args.path.endsWith(".tsx") ? "tsx" : "ts",
          };
        });
      },
    },
  ],
});
const entry = Object.entries(result.metafile.outputs).find(([, o]) => o.entryPoint);
const entryName = entry[0].split("/").pop();

// 3. Small shell with loading hint (removed by app on mount via root
//    replacement; hint lives inside root div).
const html = `<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover, user-scalable=no" />
    <meta name="color-scheme" content="light dark" />
    <link rel="icon" href="data:," />
    <title>多人互动赛车游戏</title>
    <link rel="stylesheet" href="./assets/${cssName}" />
  </head>
  <body>
    <div data-generated-space-root="">
      <div id="race-loading" style="position:fixed;inset:0;display:flex;flex-direction:column;gap:12px;align-items:center;justify-content:center;background:#0b1220;color:#e5e7eb;font-family:system-ui,sans-serif">
        <div style="font-size:20px;font-weight:600">多人互动赛车游戏</div>
        <div style="font-size:14px;opacity:.75">正在加载赛车资源…首次打开稍慢，之后走缓存</div>
      </div>
    </div>
    <script type="module" src="./assets/${entryName}"></script>
  </body>
</html>
`;
writeFileSync(join(distDir, "index.html"), html);
for (const [file, o] of Object.entries(result.metafile.outputs)) {
  console.log(`${file.split("/").pop()} ${(o.bytes / 1024).toFixed(0)} KiB`);
}
console.log(`index.html ${(html.length / 1024).toFixed(1)} KiB, css ${(css.length / 1024).toFixed(0)} KiB, entry ${entryName}`);
