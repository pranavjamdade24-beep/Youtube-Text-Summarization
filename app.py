import validators
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader

## Streamlit app

##st.set_page_config(page_title="Langchain Text Summarization for YouTube Videos or Webpages")
st.title("Langchain Text Summarization for YouTube Videos or Webpages")
st.subheader('Summarize the URL')


## Get the Groq Api key and URL
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", value="", type="password")
    ##llm=ChatGroq(model="gemma2-9b-it", groq_api_key=groq_api_key)


generic_url= st.text_input("URL",label_visibility="collapsed")

llm=ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=groq_api_key)


prompt_template = """Write a concise summary of the following content in 300 words or less: 
Content: {text}
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

if st.button("Summarize the content"):
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide both the Groq API Key and the URL.")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL.")

    else:
        try:
            with st.spinner("Loading content..."):
                if "youtube.com" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(generic_url, add_video_info=False)
                else:
                    loader = UnstructuredURLLoader(urls=[generic_url],ssl_verify=False,
                                                   headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_10_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"})
                    
                docs=loader.load()

                ## Chain to summarize the content

                chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                output_summary = chain.run(docs)

                st.success(output_summary)
        except Exception as e:
            st.exception(f"An error occurred: {e}")
