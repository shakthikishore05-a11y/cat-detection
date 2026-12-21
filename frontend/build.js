"use strict";

const fs = require("node:fs/promises");
const path = require("node:path");

const FRONTEND_DIR = __dirname;
const OUTPUT_DIR = path.join(FRONTEND_DIR, "dist");
const STATIC_FILES = ["index.html", "style.css", "script.js"];

async function build() {
  const apiBaseUrl = (process.env.CAT_DETECTION_API_URL || "").trim().replace(/\/+$/, "");
  if (apiBaseUrl) {
    const parsedUrl = new URL(apiBaseUrl);
    if (!["http:", "https:"].includes(parsedUrl.protocol)) {
      throw new Error("CAT_DETECTION_API_URL must use HTTP or HTTPS.");
    }
    if (parsedUrl.username || parsedUrl.password || parsedUrl.pathname !== "/" || parsedUrl.search || parsedUrl.hash) {
      throw new Error("CAT_DETECTION_API_URL must be an origin without credentials, path, query, or fragment.");
    }
    if (process.env.VERCEL === "1" && parsedUrl.protocol !== "https:") {
      throw new Error("CAT_DETECTION_API_URL must use HTTPS for Vercel deployments.");
    }
  } else if (process.env.VERCEL === "1") {
    throw new Error(
      "CAT_DETECTION_API_URL is required on Vercel so the frontend can reach its Render backend."
    );
  }

  await fs.mkdir(OUTPUT_DIR, { recursive: true });
  for (const filename of STATIC_FILES) {
    await fs.copyFile(
      path.join(FRONTEND_DIR, filename),
      path.join(OUTPUT_DIR, filename)
    );
  }

  const config = `globalThis.CATSCAN_CONFIG = Object.freeze(${JSON.stringify({ apiBaseUrl })});\n`;
  await fs.writeFile(path.join(OUTPUT_DIR, "config.js"), config, "utf8");
  console.log(`Static frontend built in ${OUTPUT_DIR}`);
}

build().catch((error) => {
  console.error(`Frontend build failed: ${error.message}`);
  process.exitCode = 1;
});
