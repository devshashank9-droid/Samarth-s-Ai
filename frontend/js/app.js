/**
 * Samarth's AI Sovereign Workbench - Frontend Web Application
 * Handles chat messaging, slash commands autocomplete (/tree, /files, etc.),
 * visual directory tree, remembered file memory, local RAG upload, and voice controls.
 */

// Available Slash Commands Directory
const AVAILABLE_COMMANDS = [
  { cmd: '/tree', desc: 'Display actual project directory tree on disk', icon: '🌳', hint: 'Shows files & folders' },
  { cmd: '/files', desc: 'View remembered file locations across sessions', icon: '📂', hint: 'Persistent SQLite memory' },
  { cmd: '/status', desc: 'Check GPU VRAM, LLM engine & system health', icon: '📊', hint: 'Live telemetry' },
  { cmd: '/models', desc: 'List all locally available AI models', icon: '🤖', hint: 'Local Ollama models' },
  { cmd: '/new', desc: 'Initialize a fresh conversation session', icon: '➕', hint: 'Reset session ID' },
  { cmd: '/clear', desc: 'Clear chat messages from screen', icon: '🧹', hint: 'Clean chat view' },
  { cmd: '/mic', desc: 'Toggle voice input / push-to-talk recording', icon: '🎤', hint: 'Speech to text' },
  { cmd: '/rag', desc: 'Upload & ingest document into local RAG', icon: '📚', hint: 'ChromaDB embeddings' },
  { cmd: '/tickets', desc: 'View pending file edit confirmation tickets', icon: '🎫', hint: 'Human in the loop' },
  { cmd: '/help', desc: 'Show all workbench commands and guide', icon: '❓', hint: 'Help manual' }
];

// App State
let currentSessionId = localStorage.getItem('samarth_active_session') || null;
let isRecording = false;
let speechRecognizer = null;
let autocompleteActiveIndex = 0;
let filteredCommands = [];

// DOM References
const chatInput = document.getElementById('chat-input');
const btnSend = document.getElementById('btn-send');
const btnMic = document.getElementById('btn-mic');
const messagesContainer = document.getElementById('messages-container');
const typingIndicator = document.getElementById('typing-indicator');
const welcomeHero = document.getElementById('welcome-hero');
const autocompletePopover = document.getElementById('command-autocomplete');
const headerModelName = document.getElementById('header-model-name');
const ticketsBadgeText = document.getElementById('tickets-badge-text');

// Init on Page Load
document.addEventListener('DOMContentLoaded', () => {
  initSystemStatus();
  initCommandAutocomplete();
  initVoiceInterface();
  initTextareaAutoGrow();
  initEventListeners();
  checkPendingTickets();
  
  if (currentSessionId) {
    loadSessionHistory(currentSessionId);
  } else {
    createNewSession(false);
  }
});

// -------------------------------------------------------------
// System Status & Header Telemetry
// -------------------------------------------------------------

async function initSystemStatus() {
  try {
    const res = await fetch('/api/status');
    if (!res.ok) throw new Error('Status offline');
    const data = await res.json();
    const codingModel = data.coding_model || 'qwen2.5-coder:latest';
    const reasoningModel = data.reasoning_model || 'llama3.2:latest';
    headerModelName.innerHTML = `<span style="color: var(--accent-purple); font-weight: 700;">Coder: ${codingModel}</span> <span style="color: var(--text-dim); margin: 0 4px;">|</span> <span style="color: var(--accent-cyan);">Reasoning: ${reasoningModel}</span>`;
    headerModelName.title = `Coding Agent: ${codingModel} (Qwen 2.5 Coder) | Reasoning: ${reasoningModel} | GPU: ${data.gpu_info}`;
  } catch (err) {
    headerModelName.textContent = "Offline / Connecting...";
  }
}

async function checkPendingTickets() {
  try {
    const res = await fetch('/api/tickets');
    const data = await res.json();
    if (data.count > 0) {
      ticketsBadgeText.textContent = `Tickets (${data.count})`;
      ticketsBadgeText.style.color = 'var(--accent-red)';
    } else {
      ticketsBadgeText.textContent = 'Tickets';
      ticketsBadgeText.style.color = '';
    }
  } catch (err) {
    // Silent fail
  }
}

// -------------------------------------------------------------
// Command Autocomplete Engine ("/tree", "/files", etc.)
// -------------------------------------------------------------

function initCommandAutocomplete() {
  chatInput.addEventListener('input', () => {
    const val = chatInput.value;
    if (val.startsWith('/')) {
      const query = val.toLowerCase().trim();
      filteredCommands = AVAILABLE_COMMANDS.filter(c => c.cmd.toLowerCase().startsWith(query));
      if (filteredCommands.length > 0) {
        renderAutocompleteList(filteredCommands);
        autocompletePopover.style.display = 'flex';
      } else {
        autocompletePopover.style.display = 'none';
      }
    } else {
      autocompletePopover.style.display = 'none';
    }
  });

  chatInput.addEventListener('keydown', (e) => {
    if (autocompletePopover.style.display === 'flex' && filteredCommands.length > 0) {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        autocompleteActiveIndex = (autocompleteActiveIndex + 1) % filteredCommands.length;
        updateAutocompleteActive();
        return;
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        autocompleteActiveIndex = (autocompleteActiveIndex - 1 + filteredCommands.length) % filteredCommands.length;
        updateAutocompleteActive();
        return;
      } else if (e.key === 'Enter' || e.key === 'Tab') {
        e.preventDefault();
        selectAutocompleteCommand(filteredCommands[autocompleteActiveIndex]);
        return;
      } else if (e.key === 'Escape') {
        autocompletePopover.style.display = 'none';
        return;
      }
    }

    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  });

  // Close popover when clicking outside
  document.addEventListener('click', (e) => {
    if (!autocompletePopover.contains(e.target) && e.target !== chatInput) {
      autocompletePopover.style.display = 'none';
    }
  });
}

function renderAutocompleteList(commands) {
  autocompleteActiveIndex = 0;
  autocompletePopover.innerHTML = commands.map((c, i) => `
    <div class="autocomplete-item ${i === 0 ? 'active' : ''}" data-index="${i}">
      <div class="autocomplete-left">
        <span style="font-size: 1.1rem;">${c.icon}</span>
        <div>
          <span class="autocomplete-cmd">${c.cmd}</span>
          <span class="autocomplete-desc"> — ${c.desc}</span>
        </div>
      </div>
      <div class="autocomplete-hint">${c.hint}</div>
    </div>
  `).join('');

  autocompletePopover.querySelectorAll('.autocomplete-item').forEach(item => {
    item.addEventListener('click', () => {
      const idx = parseInt(item.getAttribute('data-index'));
      selectAutocompleteCommand(commands[idx]);
    });
  });
}

function updateAutocompleteActive() {
  const items = autocompletePopover.querySelectorAll('.autocomplete-item');
  items.forEach((item, idx) => {
    if (idx === autocompleteActiveIndex) {
      item.classList.add('active');
      item.scrollIntoView({ block: 'nearest' });
    } else {
      item.classList.remove('active');
    }
  });
}

function selectAutocompleteCommand(command) {
  if (!command) return;
  autocompletePopover.style.display = 'none';
  if (command.cmd === '/rag') {
    openRagModal();
    return;
  }
  if (['/tree', '/files', '/status', '/models', '/new', '/clear', '/help'].includes(command.cmd)) {
    runQuickCommand(command.cmd);
  } else {
    chatInput.value = command.cmd + ' ';
    chatInput.focus();
  }
}

function runQuickCommand(cmd) {
  chatInput.value = cmd;
  handleSendMessage();
}

function insertPrompt(text) {
  chatInput.value = text;
  chatInput.focus();
  handleSendMessage();
}

// -------------------------------------------------------------
// Chat Dispatch & Message Rendering
// -------------------------------------------------------------

async function handleSendMessage() {
  const text = chatInput.value.trim();
  if (!text) return;

  // Clear input & reset auto-grow
  chatInput.value = '';
  chatInput.style.height = 'auto';
  autocompletePopover.style.display = 'none';

  // Hide welcome hero on first message
  if (welcomeHero) {
    welcomeHero.style.display = 'none';
  }

  // Intercept frontend-only clear
  if (text.toLowerCase() === '/clear' || text.toLowerCase() === 'clear') {
    clearChatMessages();
    showToast("Chat cleared, Sir.");
    return;
  }

  // Intercept bare /rag command to open modal
  if (text.toLowerCase() === '/rag' || text.toLowerCase() === 'rag') {
    openRagModal();
    showToast("Opened RAG Knowledge Base, Sir.");
    return;
  }

  // Render User Message
  appendMessageBubble({
    role: 'user',
    content: text,
    timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  });

  // Show Typing indicator
  typingIndicator.style.display = 'flex';
  scrollToBottom();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt: text,
        session_id: currentSessionId
      })
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Network error' }));
      throw new Error(err.detail || 'Request failed');
    }

    const data = await res.json();
    currentSessionId = data.session_id;
    localStorage.setItem('samarth_active_session', currentSessionId);

    // Render Assistant Message
    appendMessageBubble({
      role: 'assistant',
      content: data.response_text,
      intent: data.intent,
      model_used: data.model_used,
      tools_invoked: data.tools_invoked,
      data: data.data,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    });

    // Check for tickets updates
    checkPendingTickets();

  } catch (error) {
    appendMessageBubble({
      role: 'assistant',
      content: `Sir, an error occurred while processing: ${error.message}`,
      intent: 'GENERAL',
      model_used: "Samarth's AI",
      tools_invoked: ['ErrorHandler'],
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    });
  } finally {
    typingIndicator.style.display = 'none';
    scrollToBottom();
  }
}

function appendMessageBubble(msg) {
  const row = document.createElement('div');
  row.className = `message-row ${msg.role}`;

  const isUser = msg.role === 'user';
  const avatarText = isUser ? '👤' : '⚡';

  let intentBadgeHtml = '';
  if (!isUser && msg.intent) {
    const intentClass = msg.intent.toLowerCase();
    intentBadgeHtml = `<span class="intent-badge ${intentClass}">${msg.intent}</span>`;
  }

  const formattedContent = isUser ? escapeHtml(msg.content) : parseMarkdown(msg.content);

  row.innerHTML = `
    <div class="message-avatar">${avatarText}</div>
    <div class="message-body-wrapper">
      <div class="message-meta">
        ${!isUser ? `<strong>Samarth's AI</strong> ${intentBadgeHtml}` : '<strong>You</strong>'}
        <span>${msg.timestamp || ''}</span>
      </div>
      <div class="message-bubble">
        ${formattedContent}
      </div>
      ${!isUser ? `
        <div class="assistant-actions">
          <button class="btn-message-action" onclick="speakMessageText(this)" title="Speak aloud (TTS)">
            🔊 Speak
          </button>
          <button class="btn-message-action" onclick="copyMessageText(this)" title="Copy text">
            📋 Copy
          </button>
          ${msg.data && msg.data.tree ? `
            <button class="btn-message-action" onclick="openTreeDrawer('${escapeHtml(msg.data.target_path || '')}')" style="color: var(--accent-cyan);">
              🌳 Open Tree Explorer
            </button>
          ` : ''}
          ${msg.data && msg.data.remembered_files ? `
            <button class="btn-message-action" onclick="openFilesDrawer()" style="color: var(--accent-yellow);">
              📂 View Remembered Files
            </button>
          ` : ''}
          ${msg.intent === 'RAG_QUERY' ? `
            <button class="btn-message-action" onclick="openRagModal()" style="color: var(--accent-cyan);">
              📚 RAG Knowledge Base
            </button>
          ` : ''}
        </div>
      ` : ''}
    </div>
  `;

  messagesContainer.appendChild(row);
  scrollToBottom();
}

function scrollToBottom() {
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function clearChatMessages() {
  messagesContainer.innerHTML = '';
  if (welcomeHero) {
    welcomeHero.style.display = 'block';
    messagesContainer.appendChild(welcomeHero);
  }
}

// -------------------------------------------------------------
// Markdown & Code Highlighter Parser
// -------------------------------------------------------------

function parseMarkdown(md) {
  if (!md) return '';

  let html = md;

  // Code Blocks: ```lang ... ```
  html = html.replace(/```([a-zA-Z0-9_\-\+]*)\n([\s\S]*?)```/g, (match, lang, code) => {
    const safeCode = escapeHtml(code.trim());
    const displayLang = lang || 'code';
    return `
      <div class="code-block-container">
        <div class="code-block-header">
          <span>${displayLang}</span>
          <button class="btn-copy-code" onclick="copyCodeBlock(this)">
            📋 Copy Code
          </button>
        </div>
        <pre class="code-block-content"><code>${safeCode}</code></pre>
      </div>
    `;
  });

  // Inline Code: `code`
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

  // Headings
  html = html.replace(/^### (.*$)/gim, '<h3>$1</h3>');
  html = html.replace(/^## (.*$)/gim, '<h2>$1</h2>');
  html = html.replace(/^# (.*$)/gim, '<h1>$1</h1>');

  // Bold & Italic
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');

  // Blockquotes
  html = html.replace(/^> (.*$)/gim, '<blockquote>$1</blockquote>');

  // Tables
  html = html.replace(/\|(.+)\|/g, (match) => {
    const cells = match.split('|').filter(c => c.trim() !== '');
    if (cells.some(c => c.includes('---'))) {
      return ''; // separator row
    }
    const isHeader = !match.includes('`');
    const cellTag = isHeader ? 'th' : 'td';
    const row = cells.map(c => `<${cellTag}>${c.trim()}</${cellTag}>`).join('');
    return `<tr>${row}</tr>`;
  });
  html = html.replace(/(<tr>.+<\/tr>\s*)+/g, '<table>$&</table>');

  // Lists
  html = html.replace(/^\s*-\s+(.*$)/gim, '<li>$1</li>');
  html = html.replace(/(<li>.*<\/li>)/gim, '<ul>$1</ul>');
  html = html.replace(/<\/ul>\s*<ul>/g, '');

  // Paragraphs
  html = html.split('\n\n').map(p => {
    if (p.startsWith('<h') || p.startsWith('<table') || p.startsWith('<ul') || p.startsWith('<blockquote') || p.startsWith('<div class="code-block')) {
      return p;
    }
    return `<p>${p.replace(/\n/g, '<br>')}</p>`;
  }).join('');

  return html;
}

function escapeHtml(text) {
  const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
  return text.replace(/[&<>"']/g, m => map[m]);
}

function copyCodeBlock(btn) {
  const codeEl = btn.closest('.code-block-container').querySelector('code');
  if (codeEl) {
    navigator.clipboard.writeText(codeEl.innerText);
    const orig = btn.innerText;
    btn.innerText = '✔ Copied!';
    setTimeout(() => { btn.innerText = orig; }, 2000);
  }
}

function copyMessageText(btn) {
  const bubble = btn.closest('.message-body-wrapper').querySelector('.message-bubble');
  if (bubble) {
    navigator.clipboard.writeText(bubble.innerText);
    showToast("Message copied to clipboard, Sir.");
  }
}

function speakMessageText(btn) {
  const bubble = btn.closest('.message-body-wrapper').querySelector('.message-bubble');
  if (!bubble) return;
  const text = bubble.innerText;

  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.05;
    window.speechSynthesis.speak(utterance);
    showToast("🔊 Speaking aloud, Sir...");
  } else {
    // Fallback to backend TTS
    fetch('/api/voice/speak', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text })
    });
  }
}

// -------------------------------------------------------------
// Voice & Microphone Controls
// -------------------------------------------------------------

function initVoiceInterface() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRecognition) {
    speechRecognizer = new SpeechRecognition();
    speechRecognizer.continuous = false;
    speechRecognizer.interimResults = true;
    speechRecognizer.lang = 'en-US';

    speechRecognizer.onstart = () => {
      isRecording = true;
      btnMic.classList.add('recording');
      btnMic.title = "Listening... speak now, Sir.";
      chatInput.placeholder = "Listening for your voice, Sir...";
    };

    speechRecognizer.onresult = (event) => {
      let transcript = '';
      for (let i = event.resultIndex; i < event.results.length; ++i) {
        transcript += event.results[i][0].transcript;
      }
      chatInput.value = transcript;
    };

    speechRecognizer.onerror = (event) => {
      isRecording = false;
      btnMic.classList.remove('recording');
      chatInput.placeholder = "Ask Samarth's AI, or type '/' for commands...";
      showToast(`Mic Notice: ${event.error || 'Check microphone'}`, 'error');
    };

    speechRecognizer.onend = () => {
      isRecording = false;
      btnMic.classList.remove('recording');
      chatInput.placeholder = "Ask Samarth's AI, or type '/' for commands...";
      if (chatInput.value.trim().length > 0) {
        handleSendMessage();
      }
    };
  }
}

function toggleVoiceRecording() {
  if (speechRecognizer) {
    if (isRecording) {
      speechRecognizer.stop();
    } else {
      speechRecognizer.start();
    }
  } else {
    // Fallback: Trigger backend faster-whisper VAD recording
    triggerBackendVoiceRecording();
  }
}

async function triggerBackendVoiceRecording() {
  btnMic.classList.add('recording');
  showToast("🎤 Backend microphone recording active (speak now)...");
  try {
    const res = await fetch('/api/voice/listen', { method: 'POST' });
    const data = await res.json();
    if (data.transcription) {
      chatInput.value = data.transcription;
      handleSendMessage();
    } else {
      showToast("Sir, no speech was detected.");
    }
  } catch (err) {
    showToast(`Mic Error: ${err.message}`, 'error');
  } finally {
    btnMic.classList.remove('recording');
  }
}

// -------------------------------------------------------------
// Session Management
// -------------------------------------------------------------

async function createNewSession(notify = true) {
  try {
    const res = await fetch('/api/sessions/new', { method: 'POST' });
    const data = await res.json();
    currentSessionId = data.session_id;
    localStorage.setItem('samarth_active_session', currentSessionId);
    clearChatMessages();
    if (notify) {
      showToast(`Fresh session started: ${currentSessionId}`, 'success');
    }
  } catch (err) {
    showToast("Could not create fresh session", 'error');
  }
}

async function loadSessionHistory(sessionId) {
  try {
    const res = await fetch(`/api/sessions/${sessionId}/history`);
    const data = await res.json();
    if (data.messages && data.messages.length > 0) {
      if (welcomeHero) welcomeHero.style.display = 'none';
      messagesContainer.innerHTML = '';
      data.messages.forEach(m => {
        appendMessageBubble({
          role: m.role,
          content: m.content,
          model_used: m.model_used,
          tools_invoked: m.tools_invoked,
          timestamp: m.timestamp ? m.timestamp.slice(11, 16) : ''
        });
      });
    }
  } catch (err) {
    // Fallback to fresh session
    createNewSession(false);
  }
}

// -------------------------------------------------------------
// Side Drawers & Modals (/tree, /files, /status, /rag, /tickets)
// -------------------------------------------------------------

// 1. Project Directory Tree (/tree)
async function openTreeDrawer(targetPath = null) {
  document.getElementById('tree-drawer-backdrop').classList.add('active');
  document.getElementById('tree-drawer').classList.add('active');
  if (targetPath) {
    const inputEl = document.getElementById('tree-path-input');
    if (inputEl) inputEl.value = targetPath;
  }
  loadProjectTree();
}

function resetProjectTree() {
  const inputEl = document.getElementById('tree-path-input');
  if (inputEl) inputEl.value = '';
  loadProjectTree();
}

function closeTreeDrawer() {
  document.getElementById('tree-drawer-backdrop').classList.remove('active');
  document.getElementById('tree-drawer').classList.remove('active');
}

async function loadProjectTree() {
  const contentEl = document.getElementById('tree-view-content');
  const pathInput = document.getElementById('tree-path-input');
  const target = pathInput ? pathInput.value.trim() : '';

  contentEl.textContent = target ? `Generating tree for '${target}'...` : 'Generating project directory tree...';
  try {
    const url = target ? `/api/tree?path=${encodeURIComponent(target)}&max_depth=3` : '/api/tree?max_depth=3';
    const res = await fetch(url);
    const data = await res.json();
    contentEl.textContent = data.ascii_tree;
    const displayTarget = data.target_path && data.target_path !== '.' ? data.target_path : 'Root: Full Project';
    document.getElementById('tree-path-label').textContent = `Target: ${displayTarget}`;
  } catch (err) {
    contentEl.textContent = `Error loading tree: ${err.message}`;
  }
}

// 2. Remembered Files Drawer (/files)
async function openFilesDrawer() {
  document.getElementById('files-drawer-backdrop').classList.add('active');
  document.getElementById('files-drawer').classList.add('active');
  loadRememberedFiles();
}

function closeFilesDrawer() {
  document.getElementById('files-drawer-backdrop').classList.remove('active');
  document.getElementById('files-drawer').classList.remove('active');
}

async function loadRememberedFiles() {
  const listEl = document.getElementById('remembered-files-list');
  const filterInput = document.getElementById('files-filter-input');
  const pattern = filterInput ? filterInput.value.trim() : '';

  listEl.innerHTML = '<div style="color: var(--text-dim);">Loading remembered file locations...</div>';
  try {
    const url = pattern ? `/api/files?pattern=${encodeURIComponent(pattern)}` : '/api/files';
    const res = await fetch(url);
    const data = await res.json();
    document.getElementById('files-count-label').textContent = `${data.count} file(s) in persistent memory`;

    if (!data.files || data.files.length === 0) {
      listEl.innerHTML = '<div style="color: var(--text-dim); padding: 12px 0;">No matching file locations recorded, Sir.</div>';
      return;
    }

    listEl.innerHTML = data.files.map(f => `
      <div style="background: var(--bg-dark); border: 1px solid var(--border-color); border-radius: var(--radius-sm); padding: 12px; margin-bottom: 10px;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
          <span style="font-weight: 700; color: var(--accent-cyan); font-family: var(--font-mono); font-size: 0.88rem;">${escapeHtml(f.file_name)}</span>
          <span class="intent-badge general">${escapeHtml(f.language || 'text')}</span>
        </div>
        <div style="font-size: 0.75rem; color: var(--text-dim); margin-bottom: 6px; word-break: break-all;">
          ${escapeHtml(f.file_path)}
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--text-muted);">
          <span>Action: ${escapeHtml(f.action)}</span>
          <span>${escapeHtml(f.last_accessed_at ? f.last_accessed_at.slice(0, 19).replace('T', ' ') : '')}</span>
        </div>
        <div style="margin-top: 6px; display: flex; justify-content: flex-end;">
          <button class="btn-header" style="padding: 2px 8px; font-size: 0.7rem;" onclick="openTreeDrawer('${escapeHtml(f.file_name)}')">
            🌳 View Tree
          </button>
        </div>
      </div>
    `).join('');
  } catch (err) {
    listEl.innerHTML = `<div style="color: var(--accent-red);">Error: ${err.message}</div>`;
  }
}

// 3. System Status Modal (/status)
async function openStatusModal() {
  document.getElementById('status-modal-backdrop').classList.add('active');
  loadSystemStatus();
}

function closeStatusModal() {
  document.getElementById('status-modal-backdrop').classList.remove('active');
}

async function loadSystemStatus() {
  const contentEl = document.getElementById('status-modal-content');
  contentEl.innerHTML = '<div style="color: var(--text-dim);">Querying system telemetry...</div>';
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    contentEl.innerHTML = `
      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 14px;">
        <div class="hero-card">
          <div class="hero-card-title">LLM Reasoning Engine</div>
          <div style="font-family: var(--font-mono); color: var(--accent-cyan); font-size: 0.9rem;">${data.reasoning_model}</div>
          <div style="font-size: 0.75rem; color: var(--accent-green); margin-top: 4px;">✔ 100% VRAM / Fast Inference</div>
        </div>
        <div class="hero-card">
          <div class="hero-card-title">Autonomous Coding Engine</div>
          <div style="font-family: var(--font-mono); color: var(--accent-purple); font-size: 0.95rem; font-weight: 700;">${data.coding_model}</div>
          <div style="font-size: 0.75rem; color: var(--accent-purple); margin-top: 2px;">Qwen 2.5 Coder</div>
          <div style="font-size: 0.75rem; color: var(--accent-green); margin-top: 4px;">✔ Multi-Language Sandboxing & Self-Repair</div>
        </div>
        <div class="hero-card">
          <div class="hero-card-title">GPU Telemetry</div>
          <div style="font-size: 0.85rem; color: var(--text-main);">${data.gpu_info}</div>
          <div style="font-size: 0.75rem; color: var(--text-dim); margin-top: 4px;">Ollama Status: ${data.ollama_alive ? 'Active' : 'Offline'}</div>
        </div>
        <div class="hero-card">
          <div class="hero-card-title">Persistent File Memory</div>
          <div style="font-size: 1.1rem; font-weight: 700; color: var(--accent-yellow);">${data.remembered_files_count}</div>
          <div style="font-size: 0.75rem; color: var(--text-dim); margin-top: 4px;">Active Session: ${currentSessionId || 'None'}</div>
        </div>
      </div>
      <div style="margin-top: 16px; padding: 12px; background: var(--bg-dark); border: 1px solid var(--border-color); border-radius: var(--radius-sm); font-size: 0.8rem;">
        <div><strong>System Name:</strong> ${data.system_name}</div>
        <div style="margin-top: 4px; color: var(--text-muted);"><strong>Creators:</strong> ${data.creators}</div>
        <div style="margin-top: 4px; color: var(--text-dim); word-break: break-all;"><strong>Base Directory:</strong> ${data.base_directory}</div>
      </div>
    `;
  } catch (err) {
    contentEl.innerHTML = `<div style="color: var(--accent-red);">Error: ${err.message}</div>`;
  }
}

// 4. RAG Document Ingestion Modal (/rag)
async function openRagModal() {
  document.getElementById('rag-modal-backdrop').classList.add('active');
  document.getElementById('rag-upload-status').innerHTML = '';
  await loadRagStatus();
}

function closeRagModal() {
  document.getElementById('rag-modal-backdrop').classList.remove('active');
}

async function loadRagStatus() {
  const statsEl = document.getElementById('rag-stats-content');
  if (!statsEl) return;
  try {
    const res = await fetch('/api/rag/status');
    if (!res.ok) throw new Error('Failed to fetch status');
    const data = await res.json();
    const docList = data.indexed_documents && data.indexed_documents.length > 0
      ? data.indexed_documents.map(d => `<span style="display: inline-block; padding: 2px 8px; margin: 2px; background: rgba(56, 189, 248, 0.12); border-radius: 4px; border: 1px solid rgba(56, 189, 248, 0.3); font-size: 0.8rem; color: var(--accent-cyan);">📄 ${escapeHtml(d)}</span>`).join('')
      : '<span style="color: var(--text-dim); font-style: italic;">No documents currently indexed in ChromaDB.</span>';

    statsEl.innerHTML = `
      <div style="display: flex; gap: 16px; margin-bottom: 8px; flex-wrap: wrap;">
        <div><strong>Total Chunks:</strong> <span style="color: var(--accent-green); font-weight: 700;">${data.total_chunks}</span></div>
        <div><strong>Embedding Engine:</strong> <span style="color: var(--accent-purple); font-weight: 600;">${escapeHtml(data.embedding_model)}</span></div>
        <div><strong>Documents:</strong> <span style="color: var(--accent-yellow); font-weight: 600;">${data.documents_count}</span></div>
      </div>
      <div><strong>Indexed Sources:</strong></div>
      <div style="margin-top: 4px;">${docList}</div>
    `;
  } catch (err) {
    statsEl.innerHTML = `<span style="color: var(--accent-red);">Unable to retrieve knowledge base metrics: ${escapeHtml(err.message)}</span>`;
  }
}

async function resetRagKnowledgeBase() {
  if (!confirm("Sir, are you sure you want to completely clear all document chunks from your local ChromaDB knowledge base?")) {
    return;
  }
  const statusEl = document.getElementById('rag-upload-status');
  statusEl.innerHTML = `<div style="color: var(--accent-yellow);">⏳ Resetting ChromaDB vector collection...</div>`;
  try {
    const res = await fetch('/api/rag/reset', { method: 'POST' });
    const data = await res.json();
    statusEl.innerHTML = `<div style="color: var(--accent-green);">✔ ${escapeHtml(data.message)}</div>`;
    showToast("Knowledge base reset!", "success");
    await loadRagStatus();
  } catch (err) {
    statusEl.innerHTML = `<div style="color: var(--accent-red);">Reset failed: ${escapeHtml(err.message)}</div>`;
  }
}

// 5. Pending File Edit Tickets Modal (/tickets)
async function openTicketsModal() {
  document.getElementById('tickets-modal-backdrop').classList.add('active');
  const bodyEl = document.getElementById('ticket-modal-body');
  bodyEl.innerHTML = '<div style="color: var(--text-dim);">Checking pending confirmation tickets...</div>';
  try {
    const res = await fetch('/api/tickets');
    const data = await res.json();
    if (!data.tickets || data.tickets.length === 0) {
      bodyEl.innerHTML = '<div style="color: var(--text-dim); padding: 16px 0;">Sir, there are no pending file edit tickets awaiting confirmation.</div>';
      return;
    }

    bodyEl.innerHTML = data.tickets.map(t => `
      <div style="background: var(--bg-dark); border: 1px solid var(--border-color); border-radius: var(--radius-md); padding: 16px; margin-bottom: 14px;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
          <span style="font-weight: 700; color: var(--accent-yellow); font-family: var(--font-mono);">${t.ticket_id}</span>
          <span style="font-size: 0.75rem; color: var(--text-dim);">Target: <code>${t.file_path}</code></span>
        </div>
        <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 10px;">
          Reason: ${escapeHtml(t.reason)}
        </div>
        <div class="diff-viewer">${renderDiffPreview(t.diff_preview)}</div>
        <div style="display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px;">
          <button class="btn-header" style="color: var(--accent-red); border-color: rgba(239, 68, 68, 0.4);" onclick="confirmTicket('${t.ticket_id}', false)">
            ✕ Reject
          </button>
          <button class="btn-header primary" onclick="confirmTicket('${t.ticket_id}', true)">
            ✔ Approve & Apply
          </button>
        </div>
      </div>
    `).join('');
  } catch (err) {
    bodyEl.innerHTML = `<div style="color: var(--accent-red);">Error: ${err.message}</div>`;
  }
}

function closeTicketsModal() {
  document.getElementById('tickets-modal-backdrop').classList.remove('active');
}

function renderDiffPreview(diffText) {
  if (!diffText) return 'No preview available.';
  return diffText.split('\n').map(line => {
    if (line.startsWith('+') && !line.startsWith('+++')) {
      return `<div class="diff-line add">${escapeHtml(line)}</div>`;
    } else if (line.startsWith('-') && !line.startsWith('---')) {
      return `<div class="diff-line del">${escapeHtml(line)}</div>`;
    }
    return `<div>${escapeHtml(line)}</div>`;
  }).join('');
}

async function confirmTicket(ticketId, approved) {
  try {
    const res = await fetch(`/api/tickets/${ticketId}/confirm`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ approved: approved })
    });
    const result = await res.json();
    if (result.success) {
      showToast(approved ? `Ticket ${ticketId} applied successfully, Sir!` : `Ticket ${ticketId} rejected.`, 'success');
      openTicketsModal();
      checkPendingTickets();
    } else {
      showToast(`Operation failed: ${result.error}`, 'error');
    }
  } catch (err) {
    showToast(`Error confirming ticket: ${err.message}`, 'error');
  }
}

// 6. Help Modal
function openHelpModal() {
  document.getElementById('help-modal-backdrop').classList.add('active');
}

function closeHelpModal() {
  document.getElementById('help-modal-backdrop').classList.remove('active');
}

// -------------------------------------------------------------
// Drag-Drop RAG Ingestion Handling
// -------------------------------------------------------------

function initEventListeners() {
  btnSend.addEventListener('click', handleSendMessage);
  btnMic.addEventListener('click', toggleVoiceRecording);
  
  document.getElementById('btn-open-tree').addEventListener('click', openTreeDrawer);
  document.getElementById('btn-open-files').addEventListener('click', openFilesDrawer);
  document.getElementById('btn-open-status').addEventListener('click', openStatusModal);
  document.getElementById('btn-open-rag').addEventListener('click', openRagModal);
  document.getElementById('btn-open-tickets').addEventListener('click', openTicketsModal);
  document.getElementById('btn-new-session').addEventListener('click', () => createNewSession(true));

  // RAG Drag-and-Drop
  const dropZone = document.getElementById('rag-drop-zone');
  const fileInput = document.getElementById('rag-file-input');

  dropZone.addEventListener('click', () => fileInput.click());

  ['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropZone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
    });
  });

  dropZone.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      handleRagFileUpload(files[0]);
    }
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
      handleRagFileUpload(fileInput.files[0]);
    }
  });
}

async function handleRagFileUpload(file) {
  const statusEl = document.getElementById('rag-upload-status');
  statusEl.innerHTML = `<div style="color: var(--accent-cyan);">⏳ Ingesting and embedding <strong>${escapeHtml(file.name)}</strong> into local ChromaDB...</div>`;

  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/api/rag/upload', {
      method: 'POST',
      body: formData
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Upload error' }));
      throw new Error(err.detail || 'Ingestion failed');
    }
    const data = await res.json();
    statusEl.innerHTML = `
      <div style="color: var(--accent-green); padding: 10px; background: rgba(16, 185, 129, 0.1); border-radius: var(--radius-sm); border: 1px solid var(--accent-green);">
        ✔ <strong>${escapeHtml(data.filename)}</strong> ingested successfully!<br>
        <span style="font-size: 0.75rem; color: var(--text-muted);">${data.chunks_ingested} chunk(s) indexed. Total knowledge base chunks: ${data.total_knowledge_base_chunks}</span>
      </div>
    `;
    showToast(`Ingested ${file.name} into knowledge base!`, 'success');
    await loadRagStatus();
  } catch (err) {
    statusEl.innerHTML = `<div style="color: var(--accent-red);">❌ Upload failed: ${escapeHtml(err.message)}</div>`;
  }
}

// -------------------------------------------------------------
// Helpers & Utilities
// -------------------------------------------------------------

function initTextareaAutoGrow() {
  chatInput.addEventListener('input', () => {
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 140) + 'px';
  });
}

function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `<span>⚡</span> <span>${escapeHtml(message)}</span>`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(20px)';
    setTimeout(() => { toast.remove(); }, 300);
  }, 3500);
}
