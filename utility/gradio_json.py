import gradio as gr
import json
import os

# --- 1. 数据处理和展示逻辑 ---

def get_subdirectories(base_path):
    """
    获取指定路径下的所有子目录
    """
    try:
        if not os.path.exists(base_path):
            return []
        subdirs = [d for d in os.listdir(base_path) 
                   if os.path.isdir(os.path.join(base_path, d))]
        return sorted(subdirs)
    except Exception as e:
        print(f"获取子目录失败: {e}")
        return []

def load_and_format_json(file_path):
    """
    读取指定路径的 JSON 文件，并将其格式化为清晰的展示内容。
    """
    if not file_path:
        return (
            "请从左侧文件浏览器中选择一个 .json 评分报告。", 
            "等待文件选择...",
            "等待文件选择...",
            "等待文件选择...",
            "等待文件选择...",
            "请从左侧文件浏览器中选择一个 .json 评分报告。", 
            "等待文件选择...",
            "等待文件选择...",
            "等待文件选择...",
            "等待文件选择...",
            "无数据"
        )
    
    if isinstance(file_path, list):  # FileExplorer 单选可能仍返回列表
        file_path = file_path[0]
        
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        error_message = f"❌ 读取文件失败或文件格式错误: {e}"
        return (
            error_message, 
            error_message, 
            error_message, 
            error_message, 
            error_message,
            error_message, 
            error_message, 
            error_message, 
            error_message,
            "错误"
        )

    grade_1 = data.get('grade_1', {})
    grade_2 = data.get('grade_2', {})
    ocr_text_raw = data.get('ocr_text', 'N/A')
    
    # 处理 ocr_text：每个 <p>...</p> 标签后换行
    if ocr_text_raw != 'N/A':
        # 将 </p> 替换为换行，然后清理 <p> 标签
        ocr_text = ocr_text_raw.replace('</p>', '\n')
        ocr_text = ocr_text.replace('<p>', '')
        ocr_text = ocr_text.strip()  # 去除首尾空白
    else:
        ocr_text = ocr_text_raw
    
    def format_comment_markdown(comment_text, section, grade_data):
        text = comment_text.replace('亮点：', '**✅ 亮点:**\n* ')
        text = text.replace('问题：', '\n\n**❌ 问题:**\n* ')
        text = text.replace('提升建议：', '\n\n**💡 提升建议:**\n* ')
        
        score = grade_data.get(f'{section}_score', 'N/A')
        max_score = 20 if section in ['structure', 'language'] else 20
        return f"**得分: {score} / {max_score} 分**\n\n{text}"

    # Grade 1 数据
    total_score_1 = grade_1.get('total_score', 'N/A')
    level_1 = grade_1.get('level', 'N/A')

    summary_md_1 = f"""
### 🏆 评分概览 - Grade 1 ({os.path.basename(file_path)})

| 属性 | 内容 |
| :--- | :--- |
| **总分 (40分)** | **{total_score_1}** |
| **等级** | **{level_1}** |
"""
    
    overall_md_1 = f"""
**总评**

{grade_1.get('comment', 'N/A')}
"""

    content_md_1 = format_comment_markdown(grade_1.get('content_comment', 'N/A'), 'content', grade_1)
    structure_md_1 = format_comment_markdown(grade_1.get('structure_comment', 'N/A'), 'structure', grade_1)
    language_md_1 = format_comment_markdown(grade_1.get('language_comment', 'N/A'), 'language', grade_1)
    
    # Grade 2 数据
    total_score_2 = grade_2.get('total_score', 'N/A')
    level_2 = grade_2.get('level', 'N/A')

    summary_md_2 = f"""
### 🏆 评分概览 - Grade 2 ({os.path.basename(file_path)})

| 属性 | 内容 |
| :--- | :--- |
| **总分 (40分)** | **{total_score_2}** |
| **等级** | **{level_2}** |
"""
    
    overall_md_2 = f"""
**总评**

{grade_2.get('comment', 'N/A')}
"""

    content_md_2 = format_comment_markdown(grade_2.get('content_comment', 'N/A'), 'content', grade_2)
    structure_md_2 = format_comment_markdown(grade_2.get('structure_comment', 'N/A'), 'structure', grade_2)
    language_md_2 = format_comment_markdown(grade_2.get('language_comment', 'N/A'), 'language', grade_2)
    
    return (
        summary_md_1,
        overall_md_1,
        content_md_1,
        structure_md_1,
        language_md_1,
        summary_md_2,
        overall_md_2,
        content_md_2,
        structure_md_2,
        language_md_2,
        ocr_text
    )

# --- 2. Gradio UI 构建 ---

def update_file_explorer(selected_folder):
    """
    根据选择的文件夹更新文件浏览器的根目录
    """
    if not selected_folder:
        return gr.FileExplorer(root_dir="/data/weidu_new/code_25/liankao")
    
    new_root = os.path.join("/data/weidu_new/code_25/liankao", selected_folder)
    return gr.FileExplorer(root_dir=new_root, glob="**/*.json", file_count="single", height=500)

custom_css = """
#ocr_text_block, 
#ocr_text_block *, 
#ocr_text_block pre, 
#ocr_text_block code,
#ocr_text_block .code-container,
#ocr_text_block .code-wrap {
    white-space: pre-wrap !important;     /* 自动换行 */
    word-wrap: break-word !important;
    overflow-wrap: break-word !important;
    word-break: break-word !important;
    overflow-x: hidden !important;        /* 隐藏横向滚动条 */
    overflow: visible !important;
    max-width: 100% !important;
}
#ocr_text_block pre {
    font-size: 18px !important;           /* 大字体 */
    line-height: 1.8 !important;
}
"""

with gr.Blocks(title="JSON 作文评分报告浏览器") as demo:

    # ====== 兼容所有 Gradio 版本的 CSS 注入 ======
    gr.HTML("""
    <style>
    #ocr_text_block, 
    #ocr_text_block *, 
    #ocr_text_block pre, 
    #ocr_text_block code,
    #ocr_text_block .code-container,
    #ocr_text_block .code-wrap {
        white-space: pre-wrap !important;     /* 自动换行 */
        word-wrap: break-word !important;
        overflow-wrap: break-word !important;
        word-break: break-word !important;
        overflow-x: hidden !important;        /* 隐藏横向滚动条 */
        overflow: visible !important;
        max-width: 100% !important;
    }
    #ocr_text_block pre {
        font-size: 18px !important;           /* 大字体 */
        line-height: 1.8 !important;
    }
    </style>
    """)

    gr.Markdown("# 📝 Gradio 作文评分报告浏览器")
    
    with gr.Row():
        gr.Markdown("### 选择文件夹:")
        folder_dropdown = gr.Dropdown(
            choices=get_subdirectories("/data/weidu_new/code_25/liankao"),
            label="从 /data/weidu_new/code_25/liankao 选择文件夹",
            interactive=True
        )
    
    with gr.Row():
        with gr.Column(scale=1):
            file_explorer = gr.FileExplorer(
                root_dir="/data/weidu_new/code_25/liankao",
                glob="**/*.json",
                file_count="single",
                height=500
            )

        with gr.Column(scale=3):
            gr.Markdown("## 详细评分报告")

            gr.Markdown("### Grade 1 评分")
            with gr.Row():
                with gr.Column(scale=1):
                    summary_output_1 = gr.Markdown("等待文件选择...", label="评分概览 - Grade 1")
                with gr.Column(scale=2):
                    overall_comment_output_1 = gr.Markdown("等待文件选择...", label="总评 - Grade 1")

            gr.Markdown("---")

            with gr.Tabs():
                with gr.Tab("内容分 - Grade 1"):
                    content_tab_1 = gr.Markdown("等待文件选择...")

                with gr.Tab("结构分 - Grade 1"):
                    structure_tab_1 = gr.Markdown("等待文件选择...")

                with gr.Tab("语言分 - Grade 1"):
                    language_tab_1 = gr.Markdown("等待文件选择...")

            gr.Markdown("---")
            gr.Markdown("### Grade 2 评分")
            
            with gr.Row():
                with gr.Column(scale=1):
                    summary_output_2 = gr.Markdown("等待文件选择...", label="评分概览 - Grade 2")
                with gr.Column(scale=2):
                    overall_comment_output_2 = gr.Markdown("等待文件选择...", label="总评 - Grade 2")

            gr.Markdown("---")

            with gr.Tabs():
                with gr.Tab("内容分 - Grade 2"):
                    content_tab_2 = gr.Markdown("等待文件选择...")

                with gr.Tab("结构分 - Grade 2"):
                    structure_tab_2 = gr.Markdown("等待文件选择...")

                with gr.Tab("语言分 - Grade 2"):
                    language_tab_2 = gr.Markdown("等待文件选择...")

            gr.Markdown("---")

            ocr_text_output = gr.Code(
                label="原始作文文本 (OCR)",
                language="markdown",
                lines=14,
                elem_id="ocr_text_block"
            )
    
    # 绑定事件 - 文件夹选择
    folder_dropdown.change(
        fn=update_file_explorer,
        inputs=[folder_dropdown],
        outputs=[file_explorer]
    )
    
    # 绑定事件 - 文件选择
    file_explorer.change(
        fn=load_and_format_json,
        inputs=[file_explorer],
        outputs=[
            summary_output_1,
            overall_comment_output_1,
            content_tab_1,
            structure_tab_1,
            language_tab_1,
            summary_output_2,
            overall_comment_output_2,
            content_tab_2,
            structure_tab_2,
            language_tab_2,
            ocr_text_output
        ]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",   # 局域网访问
        server_port=7861,        # 修改端口也行，例如 8000
        share=False              # 不需要公网访问
    )
