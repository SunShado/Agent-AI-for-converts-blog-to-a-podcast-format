import os
import requests
from bs4 import BeautifulSoup
import agno
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.eleven_labs import ElevenLabsTools
from agno.agent import RunResponse
from agno.utils.audio import write_audio_to_file
from agno.utils.log import logger
import streamlit as st
import uuid

# Custom web scraping function
def scrape_webpage(url):
    """Simple web scraper using requests and BeautifulSoup"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
            
        # Get text content
        text = soup.get_text()
        
        # Clean up text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text
    except Exception as e:
        return f"Error scraping webpage: {str(e)}"

st.set_page_config(page_title="Article to Podcast Agent")
st.title("Friendly End to End Agent")

st.sidebar.header("API keys")

openai_api_key = st.sidebar.text_input("OpenAI API Key", type="password")
elevenlabs_api_key = st.sidebar.text_input("Elevenlabs API Key", type="password")

keys_provided = all([openai_api_key, elevenlabs_api_key])

url = st.text_input("Enter the URL of the site", "")

generate_button = st.button("Generate Podcast", disabled=not keys_provided)

if not keys_provided:
    st.warning("Please provide all keys to proceed")

if generate_button:
    if url.strip() == "":
        st.warning("Please enter article url/blog/post")
    else:
        os.environ["OPENAI_API_KEY"] = openai_api_key
        os.environ["ELEVENLABS_API_KEY"] = elevenlabs_api_key

        with st.spinner("Processing.....Scraping blog, summarizing and generating podcast"):
            try:
                # Scrape the webpage content
                scraped_content = scrape_webpage(url)
                
                if "Error scraping webpage" in scraped_content:
                    st.error(scraped_content)
                else:
                    # Create agent with ElevenLabs only
                    blog_to_podcast_agent = Agent(
                        name="Blog to Podcast Agent",
                        agent_id="blog_to_podcast_agent",
                        model=OpenAIChat(id="gpt-3.5-turbo"),
                        tools=[
                            ElevenLabsTools(
                                voice_id="uhocioefhodd",
                                model_id="eleven_multilingual_v2",
                                target_directory="audio_generation"
                            ),
                        ],
                        description="You are an AI agent that can generate audio using the ElevenLabs API",
                        instructions=[
                            "You will receive scraped blog content.",
                            "1. Create a concise summary of the blog content that is NO MORE than 2000 characters long",
                            "2. The summary should capture the main points while being engaging and conversational.",
                            "3. Use the ElevenLabsTools to convert the summary to audio",
                            "Ensure the summary is within the 2000 character limit to avoid ElevenLabs API limits."
                        ],
                        markdown=True,
                        debug_mode=True
                    )

                    # Truncate content if too long
                    if len(scraped_content) > 5000:
                        scraped_content = scraped_content[:5000] + "..."

                    podcast: RunResponse = blog_to_podcast_agent.run(
                        f"Create a podcast summary from this blog content: {scraped_content}"
                    )

                    save_dir = "audio_generations"
                    os.makedirs(save_dir, exist_ok=True)

                    if podcast.audio and len(podcast.audio) > 0:
                        filename = f"{save_dir}/podcast_{uuid.uuid4()}.wav"
                        write_audio_to_file(
                            audio=podcast.audio[0].base64_audio,
                            filename=filename
                        )

                        st.success("Podcast generated successfully!")
                        audio_bytes = open(filename, "rb").read()

                        st.audio(audio_bytes, format="audio/wav")

                        st.download_button(
                            label="Download Podcast",
                            data=audio_bytes,
                            file_name="generated_podcast.wav",
                            mime="audio/wav"
                        )

                    else:
                        st.error("No Audio was generated. Please try again.")

            except Exception as e:
                st.error(f"An Error occurred: {e}")
                logger.error(f"streamlit app error: {e}")