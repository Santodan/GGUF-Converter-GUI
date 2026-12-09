const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(require("node:path").join(__dirname, "app.js"), "utf8");
const handler = source.split('$("start").onclick=async()=>{')[1].split('\n$("stop").onclick=')[0];

async function check(config, expectedWarnings) {
  const prompts = [];
  let started = false;
  const context = {
    collect: () => config,
    meta: {convrot_formats: []},
    choices: {Q6_K: {create: true, keep: true}, Q8_0: {keep: false}},
    confirm: text => { prompts.push(text); return true; },
    api: async () => { started = true; },
    tasks: new Map(),
    document: {},
    $: () => ({replaceChildren() {}}),
    page() {}, notice() {}, poll: async () => {},
  };
  await vm.runInNewContext(`(async()=>{${handler.slice(0, handler.lastIndexOf("};"))}})()`, context);
  assert.equal(started, true);
  assert.equal(prompts.length, expectedWarnings);
  return prompts;
}

(async () => {
  await check({create: ["Q6_K"], upload: [], keep: ["Q6_K"]}, 0);
  const prompts = await check({create: ["Q6_K"], upload: [], keep: []}, 1);
  assert.match(prompts[0], /Q6_K/);
  assert.doesNotMatch(prompts[0], /Q8_0/);
  await check({create: [], upload: ["Q8_0"], keep: []}, 1);
  await check({create: ["Q6_K"], upload: ["Q6_K"], keep: ["Q6_K"]}, 0);
  await check({create: ["INT8_CONVROT"], upload: ["INT8_CONVROT"], keep: ["INT8_CONVROT"], do_upload: true}, 0);
  console.log("Start cleanup-warning tests passed.");
})().catch(error => { console.error(error); process.exitCode = 1; });
