import os

def build():
    import gradio as gr
    from image_model import predict_image
    from video_model import predict_video
    from audio_model import predict_audio
    from combined import predict_combined

    with gr.Blocks(title="BirdSight AI") as demo:
        gr.Markdown("# 🐦 BirdSight AI\nMultimodal bird species recognition")

        with gr.Tab("Photo"):
            img_in = gr.Image(type="pil", label="Upload a bird photo")
            img_out = gr.Label(num_top_classes=5, label="Predicted species")
            gr.Button("Identify").click(predict_image, img_in, img_out)

        with gr.Tab("Video"):
            vid_in = gr.Video(label="Upload a bird video (10-30 seconds)")
            vid_out = gr.Label(num_top_classes=5, label="Overall prediction")
            vid_log = gr.Textbox(label="Per-second predictions", lines=8)
            gr.Button("Identify").click(predict_video, vid_in, [vid_out, vid_log])

        with gr.Tab("Audio"):
            aud_in = gr.Audio(type="filepath", label="Upload a bird sound")
            aud_out = gr.Label(num_top_classes=5, label="Predicted species")
            aud_log = gr.Textbox(label="Detections over time", lines=8)
            gr.Button("Identify").click(predict_audio, aud_in, [aud_out, aud_log])

        with gr.Tab("Video + Audio (Combined)"):
            cv_in = gr.Video(label="Upload a bird video with sound")
            cv_table = gr.Dataframe(headers=["Species", "Image", "Audio", "Combined"],
                                    label="Results", interactive=False)
            cv_verdict = gr.Textbox(label="Verdict")
            gr.Button("Identify").click(predict_combined, cv_in, [cv_table, cv_verdict])
    return demo

if __name__ == "__main__":
    if os.path.exists("samples/test.mp3"):
        print("Warming up audio model...")
        from audio_model import predict_audio
        predict_audio("samples/test.mp3")
    build().launch()