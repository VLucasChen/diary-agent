import { defineConfig, devices } from "@playwright/test";

// Two targets. "demo": the demo build, the same page GitHub Pages serves, no server and no key.
// "live": the live page on the dev server with every /api call answered by the test itself
// (page.route), so the real page and the real request shapes are exercised without uvicorn,
// a model key or whisper.cpp.
export default defineConfig({
  testDir: "tests/e2e",
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? "github" : "list",
  use: { trace: "retain-on-failure" },
  projects: [
    { name: "demo", testIgnore: /live\..*\.spec\.ts/, use: { ...devices["Desktop Chrome"], baseURL: "http://localhost:4173" } },
    { name: "live", testMatch: /live\..*\.spec\.ts/, use: { ...devices["Desktop Chrome"], baseURL: "http://localhost:5175" } },
  ],
  webServer: [
    {
      command: "npm run build:demo && npx vite preview --port 4173 --strictPort",
      url: "http://localhost:4173",
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    },
    {
      command: "npx vite --port 5175 --strictPort",
      url: "http://localhost:5175",
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    },
  ],
});
