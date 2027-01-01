// Standalone single-file build: bundles client/src with esbuild, compiles
// Tailwind v4 CSS, and inlines JS+CSS into dist/index.html (classic script,
// </script> escaped) — same shape as the file published to tuziki.com/race.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs"; // readFileSync also used by macro-strip plugin
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const buildDir = join(root, ".build");
const distDir = join(root, "dist");
mkdirSync(buildDir, { recursive: true });
mkdirSync(distDir, { recursive: true });

// 1. Tailwind v4: theme.css (@import "tailwindcss") -> compiled CSS.
const cssOut = join(buildDir, "theme.compiled.css");
execFileSync(
  join(root, "node_modules", ".bin", "tailwindcss"),
  ["-i", join(root, "client/src/theme.css"), "-o", cssOut, "--minify"],
  { stdio: "inherit" },
);
const css = readFileSync(cssOut, "utf8");

// 2. Bundle the client. Private @hatch/space-sdk imports are aliased to
//    local stubs; the theme.css import resolves to the compiled CSS above
//    (inlined separately, so the JS side gets an empty module).
const result = await esbuild.build({
  entryPoints: [join(root, "client/src/main.tsx")],
  bundle: true,
  minify: true,
  format: "iife",
  platform: "browser",
  target: ["es2022"],
  jsx: "automatic",
  charset: "utf8",
  write: false,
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
        // Bun macro import attribute (`with { type: "macro" }`) is not
        // understood by esbuild; strip it, the fields stub takes over.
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
const js = result.outputFiles[0].text.replaceAll("</script", "<\\/script");

// 3. Inline into a single index.html.
const html = `<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover, user-scalable=no" />
    <meta name="color-scheme" content="light dark" />
    <link rel="icon" href="data:," />
    <title>多人互动赛车游戏</title>
    <style>${css}</style>
  </head>
  <body>
    <div data-generated-space-root=""></div>
    <script>"use strict";${js}</script>
  </body>
</html>
`;
const out = join(distDir, "index.html");
writeFileSync(out, html);
console.log(`dist/index.html ${(html.length / 1024).toFixed(0)} KiB (js ${(js.length / 1024).toFixed(0)} KiB, css ${(css.length / 1024).toFixed(0)} KiB)`);
