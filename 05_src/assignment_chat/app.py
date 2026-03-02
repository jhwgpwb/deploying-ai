import gradio as gr
from assignment_chat.main import globehopper_chat
from dotenv import load_dotenv
import os

from utils.logger import get_logger

_logs = get_logger(__name__)

load_dotenv('.secrets')

chat = gr.ChatInterface(
    fn=globehopper_chat,
    title="GlobeHopper",
    description=(
        "Your witty AI travel guide. Ask me about countries, travel tips, "
        "local food, cultural etiquette, or current travel news!"
    ),
    examples=[
        "Tell me about Japan.",
        "What should I know before visiting Bangkok?",
        "What are the best street food spots in Mexico City?",
        "Are there any current travel advisories for Egypt?",
    ],
)

if __name__ == "__main__":
    _logs.info('Starting GlobeHopper Chat App...')
    chat.launch(server_name="0.0.0.0")
