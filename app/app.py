import os
import torch
import gradio as gr
from diffusers import ZImagePipeline

print("正在初始化并加载模型，请稍候...")

current_dir = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(current_dir, "../ckpts/Z-Image-Turbo/") 


if not os.path.exists(model_path):
    raise FileNotFoundError(f"找不到模型路径: {model_path}，请检查路径设置。")

# 加载 Pipeline
pipe = ZImagePipeline.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=False,
    local_files_only=True
)
pipe.to("cuda")

pipe.enable_model_cpu_offload()

# [可选] 编译模型 (初次运行会变慢，如果为了调试可以注释掉)
# pipe.transformer.compile()

print("模型加载完成！")

def generate_image(prompt, height, width, num_inference_steps, guidance_scale, seed):
    """
    Gradio 调用的核心生成函数
    """

    if seed == -1:
        seed = torch.randint(0, 2**32 - 1, (1,)).item()
    
    seed = int(seed)
    generator = torch.Generator("cuda").manual_seed(seed)
    
    print(f"正在生成 | Seed: {seed} | Size: {width}x{height} | Steps: {num_inference_steps}")

    try:
        image = pipe(
            prompt=prompt,
            height=int(height),
            width=int(width),
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
        ).images[0]
        
        return image, f"Seed used: {seed}"
    except Exception as e:
        return None, f"Error: {str(e)}"

# --- 3. 构建 Gradio 界面 ---
with gr.Blocks(title="Z-Image-Turbo Generator") as demo:
    gr.Markdown("# Z-Image-Turbo Image Generation")
    
    with gr.Row():
        with gr.Column(scale=1):
            # 输入控件
            prompt_input = gr.Textbox(
                label="Prompt (提示词)",
                value="Young Chinese woman in red Hanfu, intricate embroidery. Impeccable makeup, red floral forehead pattern. Elaborate high bun, golden phoenix headdress, red flowers, beads. Holds round folding fan with lady, trees, bird. Neon lightning-bolt lamp (⚡️), bright yellow glow, above extended left palm. Soft-lit outdoor night background, silhouetted tiered pagoda (西安大雁塔), blurred colorful distant lights.",
                lines=5,
                placeholder="在此输入英文提示词..."
            )
            
            with gr.Row():
                height_input = gr.Slider(value=1024, minimum=256, maximum=2048, step=64, label="Height (高度)")
                width_input = gr.Slider(value=1024, minimum=256, maximum=2048, step=64, label="Width (宽度)")
            
            with gr.Row():
                steps_input = gr.Slider(value=9, minimum=1, maximum=50, step=1, label="Steps (步数)")
                guidance_input = gr.Slider(value=0.0, minimum=0.0, maximum=10.0, step=0.1, label="Guidance Scale (引导系数)")
            
            seed_input = gr.Number(value=42, label="Seed (随机种子, -1 为随机)", precision=0)
            
            generate_btn = gr.Button("生成图片 (Generate)", variant="primary")

        with gr.Column(scale=1):
            # 输出控件
            output_image = gr.Image(label="生成的图片", type="pil")
            output_info = gr.Textbox(label="生成信息", interactive=False)

    # 绑定事件
    generate_btn.click(
        fn=generate_image,
        inputs=[prompt_input, height_input, width_input, steps_input, guidance_input, seed_input],
        outputs=[output_image, output_info]
    )

# --- 4. 启动应用 ---
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=False, server_port=7860)