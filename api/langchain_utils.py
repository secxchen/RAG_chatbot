from typing import List
from langchain_core.documents import Document
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from enum import Enum
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from chroma_utils import vectorstore
import logging
from sentence_transformers import CrossEncoder
import streamlit as st

class Questionrewrite(BaseModel):
    rewrite_query: str = Field(description="你只需要给出重写的查询，不需要生成任何其他信息，例如你对重写的解释等")

class QuestionAnswerFromContext(BaseModel):
    answer_based_on_content: str = Field(description="根据给定的上下文和对话历史生成查询的答案。")

class RatingScore(BaseModel):
    relevance_score: float = Field(..., description="The relevance score of a document to a query.")

class LLMsProvider(Enum):
    OPENAI = "openai"
    OLLAMA = "ollama"

def get_langchain_llms_provider(provider: LLMsProvider, model_id: str = None):
    """
    Returns a llms provider based on the specified provider and model ID.

    Args:
    provider (LLMsProvider): The llms provider to use.
    model_id (str): Optional - The specific llms model ID to use .

    Returns:
    A LangChain llms provider instance.

    Raises:
    ValueError: If the specified provider is not supported.
    """
    if provider == LLMsProvider.OPENAI:
        from langchain_openai import ChatOpenAI
        import os
        from dotenv import load_dotenv
        load_dotenv()

        # Set the OpenAI API key environment variable (comment out if not using OpenAI)
        if not os.getenv('OPENAI_API_KEY'):
            os.environ["OPENAI_API_KEY"] = input("Please enter your OpenAI API key: ")
        else:
            os.environ["OPENAI_API_KEY"] = os.getenv('OPENAI_API_KEY')
        return ChatOpenAI(temperature=0, model_name="gpt-4-turbo-preview")
    elif provider == LLMsProvider.OLLAMA:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            api_key="your_api_key",
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat"
        )
    else:
        raise ValueError(f"Unsupported LLMs provider: {provider}")

def get_last_rewrite_query(original_question, chat_history):
    """
    Retrieve the last rewritten query from the thread-local storage.
    Returns:
    str: The last rewritten query.
    """
    contextualize_q_system_prompt = """你是一位 AI 助手，负责重新表述用户查询，以改进 RAG 系统中的检索效果。
    根据原始查询以及对话历史，请将其改写得更具体、更详细，并更可能检索到相关信息。
    """

    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    re_write_llm = get_langchain_llms_provider(LLMsProvider.OLLAMA)
    query_rewriter = contextualize_q_prompt | re_write_llm.with_structured_output(Questionrewrite)
    # response = query_rewriter.invoke({
    #     "input": original_question,
    #     "chat_history": chat_history
    # })
    # return response.rewrite_query
    # 调用 LLM，并捕获任何异常
    try:
        response = query_rewriter.invoke({
            "input": original_question,
            "chat_history": chat_history
        })
    except Exception as e:
        logging.error(f"[get_last_rewrite_query] LLM 调用异常，退回原问题: {e}")
        return original_question
    # 防御式检查
    if response is None:
        logging.warning("[get_last_rewrite_query] response 为 None，退回原问题")
        return original_question

    rewrite = getattr(response, "rewrite_query", None)
    if not rewrite:
        logging.warning(f"[get_last_rewrite_query] 未从 LLM 输出中解析到 rewrite_query: {response!r}，退回原问题")
        return original_question
    return rewrite

def create_question_answer_from_context_chain(model="deepseek-chat"):
    # Initialize the ChatOpenAI model with specific parameters
    llm = ChatOpenAI(
        api_key="your_api_key",
        base_url="https://api.deepseek.com/v1",
        model=model
    )
    question_answer_from_context_llm = llm
    # Define the prompt template for chain-of-thought reasoning
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的AI助手，对于下面的问题，请仅根据提供的上下文以及对话历史进行回答，不要添加任何额外的解释或信息，如果用户的问题和提供的上下文无关则根据历史对话自行与用户进行交流。"),
        ("system", "上下文: {context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "问题：{input}")
    ])

    # Create a chain by combining the prompt template and the language model
    question_answer_from_context_cot_chain = qa_prompt | question_answer_from_context_llm.with_structured_output(QuestionAnswerFromContext)
    return question_answer_from_context_cot_chain


def answer_question_from_context(question, context, chat_history, question_answer_from_context_chain):
    """
    Answer a question using the given context by invoking a chain of reasoning.

    Args:
    question: The question to be answered.
    context: The context to be used for answering the question.

    Returns:
    A dictionary containing the answer, context, and question.
    """

    input_data = {
    "input": question,
    "context": context,
    "chat_history": chat_history
    }
    #print("Answering the question from the retrieved context...")

    output = question_answer_from_context_chain.invoke(input_data)
    answer = output.answer_based_on_content
    return {"answer": answer, "context": context, "question": question}

def rerank_documents_CrossEncoder(query: str, docs: List[Document], top_n: int = 3) ->List[Document]:
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [(query, doc.page_content) for doc in docs]
    scores = cross_encoder.predict(pairs)
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    reranked_docs = [doc for doc, _ in scored_docs[:top_n]]
    return reranked_docs

def rerank_documents_llm(query: str, docs: List[Document], top_n: int = 3) ->List[Document]:
    prompt_template = PromptTemplate(
        input_variables=["query", "doc"],
        template="""On a scale of 1-10, rate the relevance of the following document to the query. Consider the specific context and intent of the query, not just keyword matches.
        Query: {query}
        Document: {doc}
        Relevance Score:"""
    )
    llm = get_langchain_llms_provider(LLMsProvider.OLLAMA)
    llm_chain = prompt_template | llm.with_structured_output(RatingScore)
    scored_docs = []
    for doc in docs:
        input_data = {"query": query, "doc": doc}
        score = llm_chain.invoke(input_data).relevance_score
        try:
            score = float(score)
        except ValueError:
            score = 0 # Default score if parsing fails
        scored_docs.append((doc, score))
    reranked_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in reranked_docs[:top_n]]

class GradeDocuments(BaseModel):
    binary_score: str = Field(description="Document are relevant to the question,'yes' or 'no'")

def get_finalcontext(question):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    original_docs = retriever.invoke(question)
    if st.session_state.get("rerank_mode") == "CrossEncoder模式":
        reranked_docs = rerank_documents_CrossEncoder(question, original_docs)
    else:
        reranked_docs = rerank_documents_llm(question, original_docs)
    finalcontext = []
    if not st.session_state.get("reliable_verification"):
        for doc in reranked_docs:
            finalcontext.append(doc.page_content)
    else:
        llm = get_langchain_llms_provider(LLMsProvider.OLLAMA)
        structured_llm_grader = llm.with_structured_output(GradeDocuments)
        system = """You are a grader assessing relevance of a retrieved document to a user question. \n
                    If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
                    It does not need to be a stringent test. The goal is to filter out erroneous retrievals. \n
                    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
        grade_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system),
                ("human", "Retrieved document: \n\n {document} \n\n User question:{question}"),
            ]
        )
        retrieval_grader = grade_prompt | structured_llm_grader
        for doc in reranked_docs:  # 遍历重排后的文档
            res = retrieval_grader.invoke({"question": question, "document": doc.page_content})
            # print(res, '\n')
            if res.binary_score == 'yes':
                finalcontext.append(doc.page_content)
    return finalcontext

class HighlightDocuments(BaseModel):
    """标识用于回答问题的文档具体段落"""
    segment: str = Field(
        ...,
        description="direct segments from used documents that answer the question, verbatim from the text"
    )

def HLdocuments(finalcontext, question, generation):
    llm = get_langchain_llms_provider(LLMsProvider.OLLAMA)
    structured_llm_highlighter = llm.with_structured_output(HighlightDocuments)
    system = """You are an advanced assistant for document search and retrieval. You are provided with:
                    1. A question.
                    2. A generated answer based on the question.
                    3. A set of documents that were referenced in generating the answer.

                    Your task is to identify and extract the exact inline segments from the provided documents that directly correspond to the content used to
                    generate the given answer. The extracted segments must be verbatim snippets from the documents, ensuring a word-for-word match with the text
                    in the provided documents.And separate fragments with spaces.

                    Ensure that:
                    - (Critical) Each segment is an exact match to a part of the document and is fully contained within the document text.
                    - The relevance of each segment to the generated answer is clear and directly supports the answer provided.
                    - (Critical) If a document was not used, do not mention it.

                    Used documents: <docs>{documents}</docs> \n\n User question: <question>{question}</question> \n\n Generated answer: <answer>{generation}</answer>

                    """
    highlight_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human",
             "Used documents: <docs>{documents}</docs> \n\n User question: <question>{question}</question> \n\n Generated answer: <answer>{generation}</answer>")
        ]
    )
    highlight_grader = highlight_prompt | structured_llm_highlighter
    # 执行高亮
    highlight_response = highlight_grader.invoke({
        "documents": finalcontext,
        "question": question,
        "generation": generation
    })
    return highlight_response.segment

class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in 'generation' answer."""

    binary_score: str = Field(
        ...,
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )

def Hallucination_detection(documents, answer):
    llm = get_langchain_llms_provider(LLMsProvider.OLLAMA)
    structured_llm_grader = llm.with_structured_output(GradeHallucinations)
    finalcontext = documents
    generation = answer
    # 构建检测链
    system = """You are a fact-checking specialist. Determine if the generated answer is fully supported by the evidence documents."""
    hallucination_prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human",
         "Evidence Documents:\n\n<facts>{documents}</facts>\n\nGenerated Answer: <answer>{generation}</answer>")
    ])
    hallucination_grader = hallucination_prompt | structured_llm_grader
    # 执行检测（确保使用正确的生成内容字段）
    detection_result = hallucination_grader.invoke({
        "documents": finalcontext,  # 使用格式化后的文本
        "generation": generation  # 假设生成结果存储在generation变量
    })
    return detection_result.binary_score



