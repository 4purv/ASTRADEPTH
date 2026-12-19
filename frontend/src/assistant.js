const $=id=>document.getElementById(id);
let context=null, version=0, busy=false, messages=[];
async function request(url,options){
  const response=await fetch(url,options),data=await response.json();
  if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:`Request failed (${response.status})`);
  return data;
}
function controls(){
  $('chat-input').disabled=!context||busy;$('chat-send').disabled=!context||busy;
  document.querySelectorAll('#chat-suggestions button').forEach(b=>b.disabled=!context||busy);
  $('chat-download').disabled=!messages.length;
}
function append(role,content){
  const item=document.createElement('div');item.className=`chat-message ${role}`;
  const label=document.createElement('strong');label.textContent=role==='user'?'You':'Terrain assistant';
  const body=document.createElement('p');body.textContent=content;item.append(label,body);$('chat-log').append(item);
  $('chat-log').scrollTop=$('chat-log').scrollHeight;messages.push({role,content});
}
function display(data){
  $('chat-mode').textContent='REMOTE AI';
  $('chat-note').textContent=data.note;$('chat-facts').textContent=data.facts.join('\n');$('chat-evidence').hidden=false;
  append('assistant',data.answer);
}
export async function openAssistant(job,surface){
  const token=++version;context={id:job.id,name:job.name,surface};messages=[];busy=true;
  $('chat-log').replaceChildren();$('chat-evidence').hidden=true;$('chat-note').textContent='Reading the saved processing report…';controls();
  $('chat-source').href=`/api/jobs/${job.id}/files/report.json`;
  $('chat-mode').textContent='REMOTE AI';
  try{const data=await request(`/api/jobs/${job.id}/facts?surface=${surface}`);if(token===version){$('chat-facts').textContent=data.facts.join('\n');$('chat-evidence').hidden=false;$('chat-note').textContent='Choose Processing summary or ask a question to call your remote LLM. No request has been sent yet.';}}
  catch(e){if(token===version)$('chat-note').textContent=e.message;}
  finally{if(token===version){busy=false;controls();}}
}
async function ask(message){
  message=message.trim();if(!message||!context||busy)return;
  const token=version,history=messages.slice(-6).map(m=>({...m,content:m.content.slice(0,2000)}));
  busy=true;append('user',message);$('chat-input').value='';$('chat-note').textContent='Preparing an explanation…';controls();
  try{const data=await request(`/api/jobs/${context.id}/chat`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message,surface:context.surface,history})});if(token===version)display(data);}
  catch(e){if(token===version){$('chat-mode').textContent='ERROR';$('chat-note').textContent=e.message;}}
  finally{if(token===version){busy=false;controls();}}
}
$('chat-form').onsubmit=e=>{e.preventDefault();ask($('chat-input').value);};
document.querySelectorAll('#chat-suggestions button').forEach(b=>b.onclick=()=>ask(b.textContent));
$('chat-download').onclick=()=>{
  const text=`ASTRADEPTH report conversation\nJob: ${context.id}\nImage: ${context.name}\nDisplayed surface: ${context.surface}\n${$('chat-note').textContent}\n\n${messages.map(m=>`${m.role.toUpperCase()}\n${m.content}`).join('\n\n')}\n\nReport facts\n${$('chat-facts').textContent}`;
  const url=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='astradepth-conversation.txt';a.click();setTimeout(()=>URL.revokeObjectURL(url),60000);
};
request('/api/capabilities').then(c=>{
  $('chat-privacy').textContent=c.chat_privacy;
  if(!context)$('chat-note').textContent=c.chat_configured?'Remote LLM configured. Open a completed reconstruction to ask about its results.':'Set ASTRA_LLM_ENDPOINT, ASTRA_LLM_API_KEY and ASTRA_LLM_MODEL in data/settings.local.json. No local AI or fallback is enabled.';
  $('provider-status').textContent=`OpenTopography key: ${c.opentopography_configured?'configured':'not configured'}. Auto uses ${c.default_dem_provider==='auto'?(c.opentopography_configured?'OpenTopography':'Tilezen'):c.default_dem_provider}. Uploaded DEM / GCP anchors take priority. Configure keys in data/settings.local.json on this laptop.`;
}).catch(e=>{$('provider-status').textContent=e.message;});
