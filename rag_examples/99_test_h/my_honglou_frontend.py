# =============================================================================
# 红楼梦 — 前端页面
# =============================================================================
# 用法：先启动后端 my_honglou_server.py，再用浏览器打开 http://127.0.0.1:8300
# 页面不显示原文，只显示：
#   - 角色说的话（一条消息一条话）
#   - 动作 / 旁白（作为系统消息单独列出）
# =============================================================================

HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>红楼梦对话</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #f6f2ec; color: #2b2320;
    font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
    height: 100vh; display: flex; flex-direction: column;
  }
  header { padding: 14px 20px; background: #7a1f2b; color: #f6f2ec; }
  header h1 { margin: 0; font-size: 18px; font-weight: 600; }
  header p { margin: 4px 0 0; font-size: 12px; opacity: .8; }
  #chat { flex: 1; overflow-y: auto; padding: 18px 20px; }
  .row { display: flex; margin: 10px 0; }
  .row.userside { justify-content: flex-end; }
  .bubble {
    max-width: 78%; padding: 10px 14px; border-radius: 12px;
    background: #fff; border: 1px solid #e6ddd2; line-height: 1.7;
    font-size: 15px; white-space: pre-wrap; word-break: break-word;
  }
  .userside .bubble { background: #556b2f; color: #fff; border-color: #556b2f; }
  .speaker { font-size: 12px; color: #8a6d5b; margin-bottom: 4px; }
  .narration {
    margin: 8px auto; text-align: center; font-size: 12px;
    color: #8a7a6a; font-style: italic; max-width: 86%;
  }
  footer { padding: 12px 20px 16px; background: #fff; border-top: 1px solid #e6ddd2; }
  .controls { display: flex; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
  select, input[type=text], button {
    font-family: inherit; font-size: 14px; padding: 8px 10px;
    border: 1px solid #d9cfc2; border-radius: 8px; background: #fff; color: #2b2320;
  }
  input[type=text] { flex: 1; min-width: 0; }
  button { background: #7a1f2b; color: #fff; border-color: #7a1f2b; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  .inputline { display: flex; gap: 10px; }
</style>
</head>
<body>
<header>
  <h1>红楼梦对话</h1>
  <p>基于 Milvus 检索 · 不显示原文 · 动作以旁白形式单独列出</p>
</header>

<div id="chat"></div>

<footer>
  <div class="controls">
    <select id="role">
      <option value="">自动选角色</option>
      <option value="林黛玉">林黛玉</option>
      <option value="薛宝钗">薛宝钗</option>
      <option value="贾宝玉">贾宝玉</option>
      <option value="王熙凤">王熙凤</option>
      <option value="贾母">贾母</option>
      <option value="史湘云">史湘云</option>
      <option value="晴雯">晴雯</option>
      <option value="袭人">袭人</option>
      <option value="探春">探春</option>
    </select>
    <button id="clear" type="button">清空对话</button>
  </div>
  <div class="inputline">
    <input id="q" type="text" placeholder="想跟他们说点什么…（回车发送）">
    <button id="send" type="button">发送</button>
  </div>
</footer>

<script>
const chat = document.getElementById("chat");
const qEl = document.getElementById("q");
const sendBtn = document.getElementById("send");
const roleEl = document.getElementById("role");
const clearBtn = document.getElementById("clear");

let history = [];   // 传给后端的上下文（只存说话内容，不存原文）

function addUser(text) {
  const row = document.createElement("div");
  row.className = "row userside";
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  row.appendChild(b);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
}

function addNarration(text) {
  const d = document.createElement("div");
  d.className = "narration";
  d.textContent = "（" + text + "）";
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
}

function addSpeech(speaker, text) {
  const row = document.createElement("div");
  row.className = "row";
  const b = document.createElement("div");
  b.className = "bubble";
  const s = document.createElement("div");
  s.className = "speaker";
  s.textContent = speaker;
  b.appendChild(s);
  b.appendChild(document.createTextNode(text));
  row.appendChild(b);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
}

// 把“（……）”这种动作/神态从说的话里拆出来，当旁白显示
function splitAction(text) {
  const actions = [];
  const speech = text.replace(/（([^）]*)）/g, (m, a) => { actions.push(a.trim()); return ""; })
                     .replace(/\\(([^)]*)\\)/g, (m, a) => { actions.push(a.trim()); return ""; })
                     .trim();
  return { actions, speech };
}

async function send() {
  const question = qEl.value.trim();
  if (!question) return;
  qEl.value = "";
  sendBtn.disabled = true;
  addUser(question);
  history.push({ role: "user", text: question });

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, role: roleEl.value, history: history.slice(0, -1) }),
    });
    const data = await resp.json();
    if (data.error) {
      addNarration("出错了：" + data.error);
    } else {
      for (const m of data.messages) {
        const { actions, speech } = splitAction(m.text || "");
        for (const a of actions) {
          if (a) addNarration(a);
        }
        if (speech) {
          addSpeech(m.speaker || "旁白", speech);
          history.push({ role: "assistant", speaker: m.speaker, text: speech });
        }
      }
    }
  } catch (e) {
    addNarration("请求失败：" + e.message);
  }
  sendBtn.disabled = false;
  qEl.focus();
}

sendBtn.addEventListener("click", send);
qEl.addEventListener("keydown", (e) => { if (e.key === "Enter") send(); });
clearBtn.addEventListener("click", () => {
  chat.innerHTML = "";
  history = [];
});
</script>
</body>
</html>
"""


def get_html():
    return HTML
