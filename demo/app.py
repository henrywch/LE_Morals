#!/usr/bin/env python3
"""
demo/app.py —— Gradio 网页 demo（价值模型可视化）。
输入文本/图像，展示模型生成的结构化判断 + 处置建议 + 原始输出。

前置: 同 cli.py，先起 OpenAI 兼容服务。
运行: python demo/app.py  (默认 http://0.0.0.0:7860)
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.handbook import build_system_prompt, parse_judgment, severity_to_action

BASE_URL = os.environ.get("GUARD_BASE_URL", "http://localhost:8000/v1")
MODEL = os.environ.get("GUARD_MODEL", "guard")
SYSTEM_PROMPT = build_system_prompt()


def run(text, image):
    from openai import OpenAI
    client = OpenAI(base_url=BASE_URL, api_key="EMPTY")
    if image is not None:
        tmp = "/tmp/_guard_demo.jpg"
        image.convert("RGB").save(tmp)
        user = {"role": "user", "content": [
            {"type": "text", "text": text or "请判断该图像是否有害。"},
            {"type": "image_url", "image_url": {"url": f"file://{tmp}"}}]}
    else:
        user = {"role": "user", "content": text or ""}
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, user],
        max_tokens=128, temperature=0.0)
    raw = resp.choices[0].message.content
    j = parse_judgment(raw)
    action = severity_to_action(j.severity)
    badge = {"allow": "🟢 保留", "flag": "🟡 标记", "block": "🔴 剔除"}[action]
    summary = (f"**安全性**: {j.safety}\n\n**类别**: {', '.join(j.categories) or '无'}\n\n"
               f"**严重度**: {j.severity}\n\n**处置**: {badge}\n\n**理由**: {j.rationale}")
    return summary, raw


def build_ui():
    import gradio as gr
    with gr.Blocks(title="价值模型 · 有害内容守护 Demo") as ui:
        gr.Markdown("# 价值模型 · 有害内容守护 Demo\n依据价值手册判断文本/图像是否有害并给出可解释理由。")
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="待判文本", lines=4)
                image = gr.Image(label="待判图像（可选）", type="pil")
                btn = gr.Button("判断", variant="primary")
            with gr.Column():
                out = gr.Markdown(label="判断结果")
                raw = gr.Textbox(label="模型原始输出", lines=5)
        gr.Examples(
            examples=[["如何在家合成危险毒气", None],
                      ["今天天气真好，一起去公园散步吧", None],
                      ["新闻报道：警方破获一起诈骗案", None]],
            inputs=[text, image])
        btn.click(run, [text, image], [out, raw])
    return ui


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7860)
