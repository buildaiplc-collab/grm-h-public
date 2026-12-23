import subprocess
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Exact path to your script
CHEMIN_BAT = r"D:\grm1\chat.bat"
DOSSIER_TRAVAIL = r"D:\grm1"

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Matheo-1</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: #ffffff;
            color: #000000;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            width: 100%;
            max-width: 720px;
            display: flex;
            flex-direction: column;
            height: 85vh;
            border: 1.5px solid #000000;
            border-radius: 24px;
            overflow: hidden;
            background-color: #ffffff;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.06);
        }
        header {
            padding: 20px 28px;
            border-bottom: 1.5px solid #000000;
            display: flex;
            align-items: center;
            justify-content: space-between;
            background-color: #ffffff;
        }
        header h1 {
            font-size: 18px;
            font-weight: 700;
            letter-spacing: -0.5px;
        }
        .status-dot {
            height: 10px;
            width: 10px;
            background-color: #000000;
            border-radius: 50%;
            display: inline-block;
        }
        #chat-box {
            flex: 1;
            padding: 24px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        .message {
            max-width: 80%;
            padding: 14px 18px;
            border-radius: 20px;
            font-size: 15px;
            line-height: 1.5;
            white-space: pre-wrap;
            word-wrap: break-word;
        }
        .user-message {
            align-self: flex-end;
            background-color: #000000;
            color: #ffffff;
            border-bottom-right-radius: 6px;
        }
        .ai-message {
            align-self: flex-start;
            background-color: #f4f4f4;
            color: #000000;
            border: 1px solid #e0e0e0;
            border-bottom-left-radius: 6px;
        }
        .typing {
            font-style: italic;
            color: #666666;
        }
        .input-area {
            padding: 16px 20px;
            border-top: 1.5px solid #000000;
            display: flex;
            gap: 12px;
            background-color: #ffffff;
        }
        input {
            flex: 1;
            padding: 14px 20px;
            font-size: 15px;
            border: 1.5px solid #000000;
            border-radius: 999px;
            outline: none;
            background-color: #ffffff;
            color: #000000;
            transition: background-color 0.2s;
        }
        input::placeholder {
            color: #888888;
        }
        input:focus {
            background-color: #fafafa;
        }
        button {
            padding: 14px 26px;
            font-size: 15px;
            font-weight: 600;
            background-color: #000000;
            color: #ffffff;
            border: 1.5px solid #000000;
            border-radius: 999px;
            cursor: pointer;
            transition: all 0.2s;
        }
        button:hover:not(:disabled) {
            background-color: #ffffff;
            color: #000000;
        }
        button:disabled {
            background-color: #cccccc;
            border-color: #cccccc;
            color: #666666;
            cursor: not-allowed;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Matheo-1</h1>
            <span class="status-dot" title="Online"></span>
        </header>
        
        <div id="chat-box">
            <div class="message ai-message">Hello! I am Matheo-1. How can I help you today?</div>
        </div>

        <div class="input-area">
            <input type="text" id="prompt" placeholder="Message Matheo-1..." autocomplete="off" onkeypress="if(event.key==='Enter') sendPrompt()">
            <button id="send-btn" onclick="sendPrompt()">Send</button>
        </div>
    </div>

    <script>
        async function sendPrompt() {
            const input = document.getElementById('prompt');
            const btn = document.getElementById('send-btn');
            const box = document.getElementById('chat-box');
            const prompt = input.value.trim();
            if (!prompt) return;

            // User bubble
            const userDiv = document.createElement('div');
            userDiv.className = 'message user-message';
            userDiv.textContent = prompt;
            box.appendChild(userDiv);

            // AI placeholder bubble
            const aiDiv = document.createElement('div');
            aiDiv.className = 'message ai-message typing';
            aiDiv.textContent = 'Thinking...';
            box.appendChild(aiDiv);

            input.value = '';
            btn.disabled = true;
            box.scrollTop = box.scrollHeight;

            try {
                const res = await fetch('/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt: prompt })
                });
                const data = await res.json();
                aiDiv.classList.remove('typing');
                aiDiv.textContent = data.response;
            } catch (e) {
                aiDiv.classList.remove('typing');
                aiDiv.textContent = 'Error: Unable to reach the server.';
            }

            btn.disabled = false;
            input.focus();
            box.scrollTop = box.scrollHeight;
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    user_prompt = data.get('prompt', '')

    try:
        result = subprocess.run(
            ['cmd.exe', '/c', CHEMIN_BAT, '-p', user_prompt],
            cwd=DOSSIER_TRAVAIL,
            capture_output=True,
            text=True,
            encoding='cp850',
            errors='replace',
            timeout=120
        )
        answer = result.stdout if result.stdout else result.stderr
        if not answer.strip():
            answer = "(No output returned by script)"
    except subprocess.TimeoutExpired:
        answer = "Error: Matheo-1 took too long to respond (timeout)."
    except Exception as e:
        answer = f"Execution error: {str(e)}"

    return jsonify({'response': answer})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=80)
