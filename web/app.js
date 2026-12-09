"use strict";
const $ = id => document.getElementById(id);
let token = new URLSearchParams(location.hash.slice(1)).get("token") || sessionStorage.getItem("workshop-token") || "";
if (token) sessionStorage.setItem("workshop-token", token);
history.replaceState(null, "", location.pathname + location.search);
let files = [], routing = {}, choices = {}, meta = {}, cursor = 0, busy = false, log = "", browserMode = "", browsing = "", tasks = new Map();
let folderTarget = null, favorites = [], repoRequest = 0;
let loadedRepositories = [];
const consoleOutput=new ConsoleBuffer();
let progress=null,lastCompletion=0,savedPresets=[];
try{savedPresets=JSON.parse(localStorage.getItem("workshop-presets")||"[]");}catch{}
if(!Array.isArray(savedPresets))savedPresets=[];
function renderSavedPresets(){
  $("saved-presets").replaceChildren();
  savedPresets.forEach((preset,index)=>{
    const group=document.createElement("span");
    group.append(button(preset.name,()=>{
      $("gguf_backend").value=preset.backend;
      for(const [q,v] of Object.entries(choices)){
        for(const key of ["create","upload","keep"])v[key]=(preset[key]||[]).includes(q);
        if(!compatible(q))v.create=false;
      }
      renderFormats();save();
    }),button("×",()=>{savedPresets.splice(index,1);localStorage.setItem("workshop-presets",JSON.stringify(savedPresets));renderSavedPresets();}));
    $("saved-presets").append(group);
  });
}
$("save-preset").onclick=()=>{
  const name=$("preset-name").value.trim();if(!name){notice("Enter a name for your selection.");return;}
  const config=collect(),existing=savedPresets.findIndex(p=>p.name===name);
  if(existing>=0&&!confirm("Replace the saved selection "+name+"?"))return;
  const preset={name,backend:config.gguf_backend,create:config.create,upload:config.upload,keep:config.keep};
  if(existing>=0)savedPresets[existing]=preset;else savedPresets.push(preset);
  localStorage.setItem("workshop-presets",JSON.stringify(savedPresets));renderSavedPresets();$("preset-name").value="";
};
renderSavedPresets();
function refreshRepoPicker(select) {
  const input = select.repoInput;
  select.replaceChildren();
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = loadedRepositories.length ? "Choose an upload repository…" : "Load my repositories to choose…";
  select.append(placeholder);
  for (const repo of loadedRepositories) {
    const option = document.createElement("option"); option.value = repo; option.textContent = repo; select.append(option);
  }
  select.value = loadedRepositories.includes(input.value) ? input.value : "";
  select.disabled = !loadedRepositories.length;
}
function addRepoPicker(input) {
  const select = document.createElement("select");
  select.className = "repo-picker";
  select.setAttribute("aria-label", "Choose upload repository");
  select.repoInput = input;
  select.onchange = () => {
    if (!select.value) return;
    input.value = select.value;
    input.dispatchEvent(new Event("change", {bubbles:true}));
  };
  input.placeholder = "Or enter username/repository manually";
  input.addEventListener("change", () => refreshRepoPicker(select));
  input.before(select);
  refreshRepoPicker(select);
}
function addFolderPicker(repoInput, folderInput) {
  const select=document.createElement("select"),status=document.createElement("small");
  select.setAttribute("aria-label","Choose repository folder");
  folderInput.before(select);folderInput.after(status);
  let request=0;
  const option=(value,text)=>{const o=document.createElement("option");o.value=value;o.textContent=text;select.append(o);};
  async function load(){
    const current=++request,repo=repoInput.value.trim();select.replaceChildren();select.disabled=true;
    option("","Repository root / type a new folder below");status.textContent="";
    if(!repo)return;
    status.textContent="Loading repository folders…";
    try{
      const data=await api("/api/hf-folders",{repo,token:$("hf_token").value});
      if(current!==request)return;
      data.folders.forEach(path=>option(path,path));
      select.value=data.folders.includes(folderInput.value)?folderInput.value:"";
      select.disabled=false;status.textContent=data.folders.length?`${data.folders.length} existing folders. You can also type a new path below.`:"No existing folders. Use the root or type a new folder below.";
    }catch(e){if(current===request)status.textContent=e.message;}
  }
  select.onchange=()=>{folderInput.value=select.value;folderInput.dispatchEvent(new Event("change",{bubbles:true}));};
  folderInput.addEventListener("change",()=>{select.value=[...select.options].some(o=>o.value===folderInput.value)?folderInput.value:"";});
  repoInput.addEventListener("change",load);
  // Token changes may make private repository folders accessible.
  folderInput.reloadFolders=load;
  if(repoInput.value)load();
}
try { favorites = JSON.parse(localStorage.getItem("workshop-favorites") || "[]"); } catch {}
const fields = ["out_mode_var","out_dir_var","gguf_backend","upload_mode_var","hf_token","hf_repo_gguf","hf_dest_gguf","hf_repo_fp8","hf_dest_fp8","do_upload","cleanup_mode","keep_dequant_var","keep_convert_var","sd_cli_path"];
function notice(text) { $("notice").textContent = text; $("notice").hidden = false; }
async function api(path, body) {
  const response = await fetch(path, {method: body === undefined ? "GET" : "POST", headers: {"Authorization":"Bearer "+token, "Content-Type":"application/json"}, body: body === undefined ? undefined : JSON.stringify(body)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Request failed");
  return result;
}
function button(text, fn) { const b=document.createElement("button");b.type="button";b.textContent=text;b.onclick=fn;return b; }
function page(id) {
  document.querySelectorAll(".page").forEach(p => p.hidden = p.id !== id);
  document.querySelectorAll(".nav").forEach(p => p.classList.toggle("active", p.dataset.page === id));
  $("page-title").textContent = document.querySelector(`[data-page="${id}"] span`).textContent;
}
document.querySelectorAll(".nav").forEach(b=>b.onclick=()=>page(b.dataset.page));
$("view-activity").onclick=()=>page("activity");
function collect() {
  const c={files:[...files], routing, create:[], upload:[], keep:[]};
  fields.forEach(id=>c[id]=$(id).type==="checkbox"?$(id).checked:$(id).value);
  for (const [q, value] of Object.entries(choices)) for (const key of ["create","upload","keep"]) if(value[key]) c[key].push(q);
  return c;
}
function save() {
  const c=collect(); delete c.hf_token;
  localStorage.setItem("workshop-settings",JSON.stringify(c)); summary();
}
function summary() {
  $("summary").textContent = `${files.length} model${files.length===1?"":"s"} selected`;
  const quants=Object.entries(choices).filter(([,v])=>v.create).map(([q])=>q);
  $("selection-summary").textContent = quants.length ? quants.join(" · ") : "No formats selected to create";
}
function addFile(path) {
  path=path.trim().replace(/^["']|["']$/g,"");if(!path||files.includes(path))return;
  files.push(path); routing[path] ||= {do_gguf:true,do_fp8:true,do_extra:true};
  renderFiles();save();
}
function renderFiles() {
  $("file-list").replaceChildren();$("routing").replaceChildren();$("repo-routing").replaceChildren();$("empty-models").hidden=files.length>0;
  files.forEach(path=>{
    const row=document.createElement("div");row.className="file";
    const info=document.createElement("div"),name=document.createElement("strong"),small=document.createElement("small");
    name.textContent=path.split(/[\\/]/).pop();small.textContent=path;info.append(name,small);
    row.append(info,button("Remove",()=>{files=files.filter(f=>f!==path);delete routing[path];renderFiles();save();}));
    $("file-list").append(row);
    const card=document.createElement("div");card.className="routing-card";
    const title=document.createElement("strong");title.textContent=name.textContent;card.append(title);
    const grid=document.createElement("div");grid.className="field-grid";routing[path] ||= {};
    for (const [key,label] of [["out","Output folder"]]) {
      const l=document.createElement("label"),input=document.createElement("input");l.textContent=label;input.value=routing[path][key]||"";
      input.onchange=()=>{routing[path][key]=input.value;save();};
      const line=document.createElement("div");line.className="input-row";
      line.append(input,button("Browse",()=>openBrowser("output",selected=>{input.value=selected;routing[path][key]=selected;save();},input.value)));
      l.append(line);grid.append(l);
    }
    card.append(grid);const checks=document.createElement("div");checks.className="checks";
    for(const [key,label] of [["do_gguf","GGUF"],["do_fp8","FP8 / INT safetensors"],["do_extra","Extract"]]){
      const l=document.createElement("label"),input=document.createElement("input");input.type="checkbox";input.checked=routing[path][key]!==false;
      input.onchange=()=>{routing[path][key]=input.checked;save();};l.append(input,document.createTextNode(" "+label));checks.append(l);
    }
    card.append(checks);$("routing").append(card);
    const repoCard=document.createElement("div");repoCard.className="routing-card";
    const repoTitle=document.createElement("strong");repoTitle.textContent=name.textContent;repoCard.append(repoTitle);
    const repoGrid=document.createElement("div");repoGrid.className="field-grid";
    const repoFields={};
    for(const [key,label] of [["gguf_r","GGUF repository"],["gguf_d","GGUF remote folder"],["fp8_r","Safetensors repository"],["fp8_d","Safetensors remote folder"]]){
      const l=document.createElement("label"),input=document.createElement("input");l.textContent=label;input.value=routing[path][key]||"";
      repoFields[key]=input;
      if(key.endsWith("_r"))input.setAttribute("list","hf-repositories");
      input.onchange=()=>{routing[path][key]=input.value;save();};l.append(input);
      if(key.endsWith("_r"))addRepoPicker(input);
      repoGrid.append(l);
    }
    addFolderPicker(repoFields.gguf_r,repoFields.gguf_d);
    addFolderPicker(repoFields.fp8_r,repoFields.fp8_d);
    repoCard.append(repoGrid);$("repo-routing").append(repoCard);
  });summary();
}
function compatible(q) {
  if (q.startsWith("FP8")||(meta.convrot_formats||[]).includes(q)) return meta.torch;
  if(["MODEL","VAE","CLIP"].includes(q))return true;
  return (meta.backend_formats?.[$("gguf_backend").value]||[]).includes(q);
}
function renderFormats() {
  $("formats-grid").replaceChildren();
  const titles=meta.group_titles||[];
  (meta.groups||[]).forEach((group,i)=>{
    if(!group.some(q=>q.startsWith("FP8")||(meta.convrot_formats||[]).includes(q)||compatible(q)))return;
    const card=document.createElement("article");card.className="card";const h=document.createElement("h2");h.textContent=titles[i]||"Formats";card.append(h);
    const table=document.createElement("table"),head=document.createElement("tr");
    for(const text of ["Format","Create","Upload","Keep"]){const th=document.createElement("th");th.textContent=text;head.append(th);}table.append(head);
    group.forEach(q=>{
      choices[q] ||= {create:false,upload:false,keep:true};
      if(!q.startsWith("FP8")&&!(meta.convrot_formats||[]).includes(q)&&!compatible(q))return;
      const row=document.createElement("tr"),name=document.createElement("td");
      name.textContent=q+(q.startsWith("FP8")?" · safetensors":(meta.convrot_formats||[]).includes(q)?" · safetensors":["MODEL","VAE","CLIP"].includes(q)?"":" · GGUF");row.append(name);
      for (const key of ["create","upload","keep"]){
        const td=document.createElement("td"),input=document.createElement("input");input.type="checkbox";input.checked=choices[q][key];input.setAttribute("aria-label",`${key} ${q}`);
        input.disabled=key==="create"&&!compatible(q);
        input.onchange=()=>{choices[q][key]=input.checked;if(key==="create"&&input.checked){choices[q].upload=true;choices[q].keep=true;renderFormats();}save();};
        td.append(input);row.append(td);
      }table.append(row);
    });card.append(table);$("formats-grid").append(card);
  });
}
fields.push("python_path_var");
fields.forEach(id=>$(id).addEventListener("change",()=>{
  if(id==="gguf_backend"){for(const q of Object.keys(choices))if(!compatible(q))choices[q].create=false;renderFormats();}
  if(id==="upload_mode_var")$("publish-routing").hidden=$("upload_mode_var").value!=="custom";
  if(id==="out_mode_var"&&$("out_mode_var").value==="custom")$("output-routing").open=true;
  save();
}));
$("add-path").onclick=()=>{addFile($("source-path").value);$("source-path").value="";};
$("source-path").onkeydown=e=>{if(e.key==="Enter"){$("add-path").click();e.preventDefault();}};
document.querySelectorAll("[data-preset]").forEach(b=>b.onclick=()=>{
  for(const [q,v] of Object.entries(choices)){
    if(b.dataset.preset==="clear"){v.create=false;v.upload=false;v.keep=false;}
    else {v.create=q===b.dataset.preset;if(v.create){v.upload=true;v.keep=true;}}
  }
  renderFormats();save();
});
$("theme").onclick=()=>{document.body.classList.toggle("light");localStorage.setItem("workshop-light",document.body.classList.contains("light"));};
if(localStorage.getItem("workshop-light")==="true")document.body.classList.add("light");
async function browse(path) {
  try{
    const result=await api("/api/browse?path="+encodeURIComponent(path||meta.home));browsing=result.path;$("browser-path").value=result.path;$("browser-entries").replaceChildren();
    $("parent-dir").onclick=()=>browse(result.parent);
    result.entries.forEach(entry=>{
      if(browserMode==="output"&&!entry.directory)return;
      $("browser-entries").append(button((entry.directory?"▸  ":"◇  ")+entry.name,()=>{
        if(entry.directory)return browse(entry.path);
        if(browserMode==="models")addFile(entry.path);
        if(browserMode==="cli"){$("sd_cli_path").value=entry.path;save();$("browser").close();}
        if(browserMode==="python"){$("python_path_var").value=entry.path;save();$("browser").close();}
      }));
    });
  }catch(e){notice(e.message);}
}
function renderFavorites(){
  $("browser-favorites").replaceChildren();
  for(const path of favorites){
    const group=document.createElement("span");
    group.append(button(path,()=>browse(path)),button("×",()=>{favorites=favorites.filter(p=>p!==path);localStorage.setItem("workshop-favorites",JSON.stringify(favorites));renderFavorites();}));
    $("browser-favorites").append(group);
  }
}
async function openBrowser(mode,target=null,initial="") {
  browserMode=mode;folderTarget=target;$("choose-folder").hidden=mode!=="output";$("browser").showModal();renderFavorites();
  try{
    const result=await api("/api/roots");$("browser-roots").replaceChildren();
    const placeholder=document.createElement("option");placeholder.value="";placeholder.textContent="Choose drive / root";$("browser-roots").append(placeholder);
    for(const path of result.roots){const option=document.createElement("option");option.value=path;option.textContent=path;$("browser-roots").append(option);}
  }catch(e){notice(e.message);}
  browse(initial||$("browser-path").value||meta.home);
}
$("browser-roots").onchange=()=>{if($("browser-roots").value)browse($("browser-roots").value);};
$("favorite-folder").onclick=()=>{if(browsing&&!favorites.includes(browsing)){favorites.push(browsing);localStorage.setItem("workshop-favorites",JSON.stringify(favorites));renderFavorites();}};
$("browse-models").onclick=()=>openBrowser("models");$("browse-output").onclick=()=>openBrowser("output");$("browse-cli").onclick=()=>openBrowser("cli");
$("browse-python").onclick=()=>openBrowser("python",null,$("python_path_var").value);
$("check-python").onclick=async()=>{
  try{const info=await api("/api/python",{python_path_var:$("python_path_var").value});notice(`Python ${info.version}: ${info.executable}. Restart to apply a changed interpreter.`);}
  catch(e){notice(e.message);}
};
let restarting=false;
$("restart-app").onclick=async()=>{
  if(!confirm("Restart the app using the selected Python? The page will reconnect automatically. Unsaved logs and task history will be cleared."))return;
  try{
    await api("/api/restart",{python_path_var:$("python_path_var").value});
    restarting=true;$("configuration").disabled=true;$("start").disabled=true;$("status").textContent="Restarting";
    let attempts=0;
    const reconnect=async()=>{
      try{const next=await api("/api/meta");if(next.instance_id!==meta.instance_id){location.reload();return;}}catch{}
      if(++attempts<60)setTimeout(reconnect,1000);
      else{notice("Could not reconnect. Check the server terminal and restart manually if needed.");$("status").textContent="Disconnected";}
    };
    setTimeout(reconnect,1000);
  }catch(e){notice(e.message);}
};
$("go-dir").onclick=()=>browse($("browser-path").value);$("browser-path").onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();browse(e.target.value);}};
$("close-browser").onclick=()=>$("browser").close();
$("choose-folder").onclick=()=>{if(folderTarget)folderTarget(browsing);else {$("out_dir_var").value=browsing;save();}$("browser").close();};
async function loadRepos(){
  const request=++repoRequest;$("repo-status").textContent="Loading your repositories…";$("hf-repositories").replaceChildren();
  loadedRepositories=[];document.querySelectorAll(".repo-picker").forEach(refreshRepoPicker);
  try{
    const data=await api("/api/hf-repos",{token:$("hf_token").value});
    if(request!==repoRequest)return;
    loadedRepositories=data.repos;
    for(const repo of data.repos){const option=document.createElement("option");option.value=repo;$("hf-repositories").append(option);}
    document.querySelectorAll(".repo-picker").forEach(refreshRepoPicker);
    document.querySelectorAll("input").forEach(input=>{if(input.reloadFolders)input.reloadFolders();});
    $("repo-status").textContent=`${data.username}: ${data.repos.length} repositories loaded. Choose an upload destination from the dropdowns below or under each model.`;
  }catch(e){if(request===repoRequest)$("repo-status").textContent=e.message;}
}
$("hf_token").addEventListener("change",loadRepos);$("load-repos").onclick=loadRepos;
for(const id of ["hf_repo_gguf","hf_repo_fp8"]){$(id).setAttribute("list","hf-repositories");addRepoPicker($(id));}
addFolderPicker($("hf_repo_gguf"),$("hf_dest_gguf"));
addFolderPicker($("hf_repo_fp8"),$("hf_dest_fp8"));
$("start").onclick=async()=>{
  try{
  const c=collect();
     const cleanupFormats=[...new Set([...c.create,...c.upload])].filter(q=>!c.keep.includes(q));
     if(cleanupFormats.length&&!confirm(`Selected formats not marked Keep: ${cleanupFormats.join(", ")}. Matching output files, including existing ones, may be deleted during cleanup. Continue?`))return;
    await api("/api/start",c);tasks.clear();document.title="Processing · Model Workshop";$("completion-banner").hidden=true;$("task-grid").replaceChildren();page("activity");notice("Processing started.");await poll();
  }catch(e){notice(e.message);}
};
$("stop").onclick=async()=>{try{await api("/api/stop",{});}catch(e){notice(e.message);}};
$("check-updates").onclick=async()=>{try{$("tool-results").textContent="Checking selected tools…";$("install-updates").disabled=true;await api("/api/check",collect());}catch(e){notice(e.message);}};
$("hub-check").onclick=async()=>{
  try{await api("/api/hub-check",collect());$("hub-install").disabled=true;$("hub-results").textContent="Checking PyPI…";}
  catch(e){notice(e.message);}
};
$("dependencies-check").onclick=async()=>{
  try{await api("/api/dependencies-check",collect());$("dependencies-install").disabled=true;$("dependencies-results").textContent="Checking selected operations…";}
  catch(e){notice(e.message);}
};
$("dependencies-install").onclick=async()=>{
  if(!confirm("Install missing or broken required packages in the active Python? PyTorch can be a large download. Restart the app afterward."))return;
  try{await api("/api/dependencies-install",collect());$("dependencies-install").disabled=true;$("dependencies-results").textContent="Installing dependencies… see Activity when pip finishes.";}
  catch(e){notice(e.message);}
};
$("hub-install").onclick=async()=>{
  if(!confirm("Upgrade huggingface_hub and its required dependencies in the active Python environment? Restart afterward to reload it."))return;
  try{await api("/api/hub-install",collect());$("hub-install").disabled=true;$("hub-results").textContent="Installing… see Activity for pip output.";}
  catch(e){notice(e.message);}
};
$("install-updates").onclick=async()=>{
  if(!confirm("Download and install the checked updates? Changed helper scripts will be backed up."))return;
  try{await api("/api/install",{});$("install-updates").disabled=true;$("tool-results").textContent="Installing…";}catch(e){notice(e.message);}
};
$("clear-log").onclick=()=>{log="";consoleOutput.clear();$("logs").textContent="";};
function renderTasks(){
  $("task-grid").replaceChildren();
  if(!progress)return;
  const table=document.createElement("table");table.className="progress-table";
  const header=document.createElement("tr");
  for(const title of ["Model",...progress.steps]){const th=document.createElement("th");th.textContent=title;th.scope="col";header.append(th);}
  table.append(header);
  for(const model of progress.models){
    const row=document.createElement("tr"),name=document.createElement("th");name.textContent=model;name.scope="row";row.append(name);
    for(const step of progress.steps){
      const state=progress.cells[model]?.[step]||"WAITING",cell=document.createElement("td");
      cell.textContent=state;cell.className="state-"+state;row.append(cell);
    }
    table.append(row);
  }
  $("task-grid").append(table);
}
function showCompletion(result){
  if(!result||result.sequence===lastCompletion)return;
  lastCompletion=result.sequence;
  const stopped=result.status==="Stopped",errors=result.errors>0;
  const title=stopped?"Processing stopped":errors?"Finished with errors":"Processing complete";
  const detail=stopped?"The job was cancelled. Review the progress grid for completed and unfinished tasks.":errors?`${result.errors} task error(s) occurred. Review the red cells and process output.`:"All processing has finished. Review your files and task results below.";
  const banner=$("completion-banner");banner.textContent=title+" — "+detail;banner.className="card"+(errors?" errors":stopped?" stopped":"");banner.hidden=false;
  $("completion-title").textContent=title;$("completion-detail").textContent=detail;
  if(!$("completion-dialog").open)$("completion-dialog").showModal();
  document.title=title+" · Model Workshop";
}
$("completion-close").onclick=()=>{$("completion-dialog").close();page("activity");};
async function poll(){
  if(restarting)return;
  const data=await api("/api/state?after="+cursor);busy=data.running||data.tool_busy;
  $("configuration").disabled=busy;$("start").disabled=busy;$("stop").disabled=!data.running;$("status").textContent=data.running?"Processing":data.tool_busy?"Updating tools":"Ready";
  for(const [seq,event] of data.events){
    cursor=seq;
    if(event[0]==="RAW"){consoleOutput.write(event[1]);}
    else if(event[0]==="NOTICE"){notice(event[1]+": "+event[2]);}
    else if(event[0]==="UPDATE_PLAN"){
      const errors=event[2];$("tool-results").textContent=event[1].length?"Available updates:\n"+event[1].join("\n"):"Selected tools are up to date.";
      if(errors&&Object.keys(errors).length)$("tool-results").textContent+="\nCheck errors:\n"+JSON.stringify(errors,null,2);
      $("install-updates").disabled=!event[1].length;
    }else if(event[0]==="DEPENDENCIES"){
      $("dependencies-results").textContent=event[1];$("dependencies-install").disabled=!event[2];
    }else if(event[0]==="HUB"){
      $("hub-results").textContent=event[1];$("hub-install").disabled=!event[2];
    }else if(event[0]==="TOOLS"){
      $("tool-results").textContent=event[1];if(event[2]){$("sd_cli_path").value=event[2];save();}
    }
  }
  progress=data.progress;renderTasks();showCompletion(data.result);
  const pre=$("logs"),atBottom=pre.scrollHeight-pre.scrollTop-pre.clientHeight<60;pre.textContent=consoleOutput.text();if(atBottom)pre.scrollTop=pre.scrollHeight;
}
async function init(){
  try{
    meta=await api("/api/meta");let stored={};try{stored=JSON.parse(localStorage.getItem("workshop-settings")||"{}");}catch{}
    for(const id of fields){if(id!=="hf_token"&&stored[id]!==undefined){if($(id).type==="checkbox")$(id).checked=stored[id];else $(id).value=stored[id];}}
    document.querySelectorAll(".repo-picker").forEach(refreshRepoPicker);
    for(const id of ["hf_dest_gguf","hf_dest_fp8"])if($(id).reloadFolders)$(id).reloadFolders();
    if(!$("sd_cli_path").value)$("sd_cli_path").value=meta.sd_cli_path;
    if(!$("python_path_var").value)$("python_path_var").value=meta.python_executable;
    if(meta.hf_environment_token)$("hf_token").placeholder="Using server environment token (leave blank to use it)";
    $("python-current").textContent=`Running Python ${meta.python_version}: ${meta.python_executable}`;
    files=stored.files||[];routing=stored.routing||{};
    for(const group of meta.groups)for(const q of group)choices[q]={create:(stored.create||[]).includes(q),upload:(stored.upload||[]).includes(q),keep:stored.keep?(stored.keep.includes(q)):true};
    for(const q of Object.keys(choices))if(!compatible(q))choices[q].create=false;
    renderFormats();renderFiles();$("publish-routing").hidden=$("upload_mode_var").value!=="custom";
    $("output-routing").open=$("out_mode_var").value==="custom";await poll();
    const loop=async()=>{try{await poll();}catch(e){$("status").textContent="Disconnected";notice(e.message);}setTimeout(loop,1000);};setTimeout(loop,1000);
  }catch(e){$("status").textContent="Not connected";notice(e.message);}
}
init();
