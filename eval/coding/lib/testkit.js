// Test helper for JavaScript tasks: test(name, fn) queues a test (fn may be async), run() runs them in order.
// CE_TESTS_ONLY / CE_TEST_REPORT as in the other helpers.
const fs = require("fs");
const assert = require("assert");
const util = require("util");

const tests = [];
const only = process.env.CE_TESTS_ONLY ? new Set(fs.readFileSync(process.env.CE_TESTS_ONLY, "utf8").split("\n")) : null;

function test(name, fn) {
  if (!only || only.has(name)) tests.push([name, fn]);
}

function withTimeout(promise, ms) {
  let timer;
  return Promise.race([promise, new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`timed out after ${ms} ms`)), ms);
  })]).finally(() => clearTimeout(timer));
}

async function run() {
  let passed = 0;
  for (const [name, fn] of tests) {
    let ok = true;
    try {
      await withTimeout(Promise.resolve().then(fn), 2000);
    } catch (e) {
      ok = false;
      const msg = e instanceof assert.AssertionError ? e.message : util.inspect(e).split("\n").slice(0, 4).join("\n  ");
      console.log(`FAIL ${name}: ${msg}`);
    }
    if (ok) passed++;
    if (process.env.CE_TEST_REPORT) fs.appendFileSync(process.env.CE_TEST_REPORT, `${ok ? "PASS" : "FAIL"}\t${name}\t0\n`);
  }
  console.log(`${passed}/${tests.length} passed`);
  process.exit(passed === tests.length ? 0 : 1);
}

module.exports = { test, run, assert };
