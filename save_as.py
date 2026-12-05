"""Download buttons that open a "Save As" dialog so the user can choose the file name and folder.

Streamlit's own st.download_button saves straight to the Downloads folder (unless the browser
is set to ask), so these buttons use the browser's File System Access API instead:

* Chrome, Edge, Brave, Opera (Windows, macOS, Linux): the operating system's native save
  dialog opens (File Explorer / Finder / GTK file chooser) with a suggested name.
* Firefox and Safari don't support that API, so a small prompt asks for the file name,
  then the file downloads under that name.
"""
import base64
import json
from typing import List, Tuple

import streamlit as st
import streamlit.components.v1 as components

# (button label, file bytes, suggested file name, MIME type)
SaveFile = Tuple[str, bytes, str, str]


def _theme_colours():
    theme = getattr(getattr(st, "context", None), "theme", None)
    is_light = getattr(theme, "type", "dark") == "light"
    if is_light:
        return {"text": "#31333f", "border": "rgba(49,51,63,0.2)", "hover": "#ff4b4b", "muted": "rgba(49,51,63,0.6)"}
    return {"text": "#fafafa", "border": "rgba(250,250,250,0.2)", "hover": "#ff4b4b", "muted": "rgba(250,250,250,0.6)"}


def save_as_buttons(files: List[SaveFile], columns: int = 4) -> None:
    """Render a row of buttons; each one opens a Save As dialog for its file."""
    payload = [
        {"label": label, "name": name, "mime": mime, "b64": base64.b64encode(data).decode("ascii")}
        for label, data, name, mime in files
    ]
    c = _theme_colours()
    html = f"""
<style>
  body {{ margin: 0; font-family: "Source Sans Pro", "Source Sans 3", sans-serif; }}
  .row {{ display: grid; grid-template-columns: repeat({columns}, 1fr); gap: 1rem; }}
  button {{
    font-family: inherit; font-size: 1rem; color: {c['text']}; background: transparent;
    border: 1px solid {c['border']}; border-radius: 0.5rem; padding: 0.4rem 0.75rem;
    min-height: 2.5rem; cursor: pointer; width: 100%;
  }}
  button:hover {{ border-color: {c['hover']}; color: {c['hover']}; }}
  button:active {{ background: {c['hover']}; color: white; }}
  #status {{ color: {c['muted']}; font-size: 0.8rem; min-height: 1.1rem; margin-top: 0.35rem; }}
</style>
<div class="row" id="row"></div>
<div id="status"></div>
<script>
const files = {json.dumps(payload)};
const host = window.parent;  // same-origin Streamlit page; its top-level window may show file pickers
const status = (msg) => document.getElementById("status").textContent = msg;

// Use the app's own font: copy the page's @font-face rules and font-family into this frame
try {{
  const css = [];
  for (const sheet of host.document.styleSheets) {{
    try {{
      for (const rule of sheet.cssRules) if (rule.type === CSSRule.FONT_FACE_RULE) css.push(rule.cssText);
    }} catch (e) {{ /* stylesheet from another origin: skip */ }}
  }}
  const style = document.createElement("style");
  style.textContent = css.join("\\n");
  document.head.appendChild(style);
  document.body.style.fontFamily = host.getComputedStyle(host.document.body).fontFamily;
}} catch (e) {{ /* keep the fallback font */ }}

function toBlob(f) {{
  const bin = atob(f.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], {{ type: f.mime }});
}}

function plainDownload(blob, name) {{
  const doc = host.document;
  const a = doc.createElement("a");
  a.href = host.URL.createObjectURL(blob);
  a.download = name;
  doc.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => host.URL.revokeObjectURL(a.href), 10000);
}}

async function save(f) {{
  const blob = toBlob(f);
  const ext = f.name.slice(f.name.lastIndexOf("."));
  if (typeof host.showSaveFilePicker === "function") {{
    try {{
      const handle = await host.showSaveFilePicker({{
        suggestedName: f.name,
        types: [{{ description: f.label + " file", accept: {{ [f.mime]: [ext] }} }}],
      }});
      const out = await handle.createWritable();
      await out.write(blob);
      await out.close();
      status("Saved as " + handle.name);
      return;
    }} catch (err) {{
      if (err.name === "AbortError") {{ status("Save cancelled."); return; }}
      console.warn("Save dialog unavailable, falling back to a name prompt:", err);
    }}
  }}
  let name = host.prompt("Save " + f.label + " file as:", f.name);
  if (name === null) {{ status("Save cancelled."); return; }}
  name = name.trim() || f.name;
  if (!name.toLowerCase().endsWith(ext.toLowerCase())) name += ext;
  plainDownload(blob, name);
  status("Downloading " + name);
}}

const row = document.getElementById("row");
files.forEach((f) => {{
  const b = document.createElement("button");
  b.textContent = f.label;
  b.title = "Choose a name and folder, then save " + f.name;
  b.onclick = () => save(f);
  row.appendChild(b);
}});
</script>
"""
    components.html(html, height=72)
