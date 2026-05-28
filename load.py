from typing import List

import bs4
import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class WebScraper:
    # Below is a minimal helper for demonstration purposes.
    def load_web_page(self,url: str, bs_kwargs: dict | None = None) -> list[Document]:
        response = requests.get(url)
        response.raise_for_status()
        soup = bs4.BeautifulSoup(response.text, "html.parser", **(bs_kwargs or {}))
        return [Document(page_content=soup.get_text(), metadata={"source": url})]


    def assert_data(self) -> List[Document]:
        # Only keep post title, headers, and content from the full HTML.
        bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
        docs = self.load_web_page(
            "https://lilianweng.github.io/posts/2023-06-23-agent/",
            bs_kwargs={"parse_only": bs4_strainer},
        )
        print(f"Total characters: {len(docs[0].page_content)}")
        return docs
    
    def split_docs(self, docs: List[Document]) -> List[Document]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True,
        )
        all_splits = text_splitter.split_documents(docs)
        return all_splits