/* Loads the deployed audit page in a real browser and checks that it works.
 *
 * `docs/audit-math.test.mjs` proves the arithmetic; this proves the wiring — that the module
 * actually loads, that the verdict renders, and that changing the inputs changes the answer.
 * A page whose maths is right and whose script tag is wrong is still a broken front door.
 *
 * Needs Playwright, so it is not part of the default CI run:
 *   node docs/check-page.mjs [url]
 */
import { chromium } from "playwright";

const url = process.argv[2] || "https://jinwovo.github.io/rag-eval-gate/";
const browser = await chromium.launch();
const page = await browser.newPage();
const problems = [];
page.on("pageerror", error => problems.push(`pageerror: ${error}`));
page.on("console", message => {
  if (message.type() === "error") problems.push(`console: ${message.text()}`);
});
page.on("requestfailed", request =>
  problems.push(`requestfailed: ${request.url()} (${request.failure()?.errorText})`));

await page.goto(url, { waitUntil: "load", timeout: 45000 });
await page.waitForFunction(() => document.getElementById("out").innerText.trim().length > 0,
                           null, { timeout: 15000 });

const unresolvable = await page.locator("#out").innerText();
console.log("--- default: Recall@5 1.00 vs 0.70 on 10 queries ---");
console.log(unresolvable.split("\n").filter(Boolean).slice(0, 10).join("\n"));

await page.locator('button[data-p^="1000|"]').click();
await page.waitForTimeout(400);
const resolvable = await page.locator("#out").innerText();
console.log("\n--- preset: 1,000 queries, +0.02 recall ---");
console.log(resolvable.split("\n").filter(Boolean).slice(0, 8).join("\n"));

const checks = {
  "default verdict says the comparison could not have been significant":
    unresolvable.includes("could not have been significant"),
  "it explains why: three queries differ":
    unresolvable.includes("3 of 10"),
  "exact interval [0.692, 1.000] shown": unresolvable.includes("0.692"),
  "width called out": unresolvable.includes("31 points"),
  "preset flips the verdict": resolvable.includes("Resolvable in principle"),
  "no page errors": problems.length === 0,
};
console.log("");
for (const [name, ok] of Object.entries(checks)) console.log(`  ${ok ? "PASS" : "FAIL"}  ${name}`);
if (problems.length) console.log("\nproblems:\n  " + problems.join("\n  "));

await page.screenshot({ path: new URL("./audit-page.png", import.meta.url).pathname.slice(1),
                        fullPage: true });
await browser.close();
if (Object.values(checks).some(ok => !ok)) process.exitCode = 1;
