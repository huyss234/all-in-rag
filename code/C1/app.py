import hashlib
import importlib.util
import io
import os
import threading
from pathlib import Path
from time import perf_counter
from urllib.parse import urldefrag
from uuid import uuid4

import streamlit as st


BACKEND = Path(__file__).resolve().with_name(
    "01_langchain_example.py"
)

MODE_LABELS = {
    "普通检索": "1",
    "跨资料对比（最多3份）": "2",
    "联网补充": "3",
}


@st.cache_resource(show_spinner=False)
def load_engine(revision):
    spec = importlib.util.spec_from_file_location(
        "food_rag_backend", BACKEND
    )
    rag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rag)

    rag.load_dotenv(
        dotenv_path=BACKEND.parents[2] / ".env"
    )

    tokenizer = rag.AutoTokenizer.from_pretrained(
        rag.EMBEDDING_MODEL
    )
    splitter = (
        rag.RecursiveCharacterTextSplitter
        .from_huggingface_tokenizer(
            tokenizer,
            chunk_size=rag.CHUNK_SIZE,
            chunk_overlap=rag.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "；", "，", " ", ""],
        )
    )
    embeddings = rag.HuggingFaceEmbeddings(
        model_name=rag.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    return (
        rag, tokenizer, splitter,
        embeddings, threading.RLock()
    )


def build_kb(documents, label):
    with lock:
        chunks, maximum = rag.split_and_check(
            documents, splitter, tokenizer
        )
        store = rag.build_store(chunks, embeddings)

    return {
        "docs": documents,
        "store": store,
        "label": label,
        "chunks": len(chunks),
        "maximum": maximum,
    }


def read_uploads(files):
    if not files:
        raise ValueError("请先上传资料。")

    documents = []

    for uploaded in files:
        name = Path(uploaded.name).name
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()[:16]

        metadata = {
            "source": f"upload://{digest}/{name}",
            "source_kind": "local",
            "filename": name,
            "title": name,
            "source_type": (
                "PDF资料"
                if name.lower().endswith(".pdf")
                else "Markdown资料"
            ),
            "published_at": "未提供",
        }

        file_docs = []

        if name.lower().endswith(".pdf"):
            reader = rag.PdfReader(io.BytesIO(data))

            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError(
                    f"{name}无法用空密码读取。"
                )

            for page_number, page in enumerate(
                reader.pages, start=1
            ):
                text = (page.extract_text() or "").strip()

                if text:
                    file_docs.append(
                        rag.Document(
                            page_content=text,
                            metadata={
                                **metadata,
                                "page": page_number,
                            },
                        )
                    )
        else:
            text = data.decode("utf-8-sig")

            if text.strip():
                file_docs.append(
                    rag.Document(
                        page_content=text,
                        metadata=metadata,
                    )
                )

        if not file_docs:
            raise ValueError(
                f"{name}没有可提取文字。"
            )

        documents.extend(file_docs)

    return documents


def evidence_header(doc, index):
    metadata = doc.metadata

    filename = (
        "不适用（网页）"
        if metadata.get("source_kind") == "web"
        else (
            metadata.get("filename")
            or Path(metadata["source"]).name
        )
    )

    page = metadata.get("page")
    page_label = (
        f"第{page}页（PDF物理页序号）"
        if page is not None
        else "不适用"
    )

    return (
        f"[证据{index}]\n"
        f"资料名称：{metadata.get('title') or filename}\n"
        f"来源文件：{filename}\n"
        f"PDF页码：{page_label}\n"
        f"来源类型：{metadata.get('source_type', '未提供')}\n"
        f"资料发布日期：{metadata.get('published_at', '未提供')}\n"
        f"原文链接：{metadata.get('url', '未提供')}\n"
    )


def answer_question(
    kb, question, mode, api_key, web_doc=None
):
    documents = list(kb["docs"])
    stores = [kb["store"]]

    if web_doc is not None:
        with lock:
            web_chunks, _ = rag.split_and_check(
                [web_doc], splitter, tokenizer
            )
            web_store = rag.build_store(
                web_chunks, embeddings
            )

        documents.append(web_doc)
        stores.append(web_store)

    llm = rag.ChatOpenAI(
        model=rag.CHAT_MODEL,
        api_key=api_key,
        base_url=rag.API_BASE,
        temperature=0,
        extra_body={
            "thinking": {"type": "disabled"},
            "max_tokens": rag.MAX_OUTPUT_TOKENS,
        },
        timeout=60,
        max_retries=1,
    )

    started = perf_counter()

    with lock:
        hits, actual_mode = rag.retrieve(
            question,
            mode,
            documents,
            stores,
            embeddings,
        )

    evidence, expanded = rag.expand_pdf_pages(
        hits, documents
    )

    if not evidence:
        raise ValueError(
            "没有检索到证据，请调整问题或补充资料。"
        )

    context = "\n\n".join(
        evidence_header(doc, index)
        + f"原文：\n{doc.page_content}"
        for index, doc in enumerate(
            evidence, start=1
        )
    )

    prompt = rag.ChatPromptTemplate.from_template(
        rag.PROMPT_TEXT
    )
    response = llm.invoke(
        prompt.format(
            question=question,
            context=context,
        )
    )

    usage = response.usage_metadata or {}

    return {
        "question": question,
        "answer": response.content,
        "evidence": evidence,
        "library": kb["label"],
        "mode": actual_mode,
        "requested_mode": mode,
        "sources": rag.count_sources(documents),
        "expanded": expanded,
        "seconds": perf_counter() - started,
        "input_tokens": usage.get(
            "input_tokens", "未返回"
        ),
        "output_tokens": usage.get(
            "output_tokens", "未返回"
        ),
        "truncated": (
            response.response_metadata or {}
        ).get("finish_reason") == "length",
    }


def search_candidates(query, api_key):
    body = rag.post_json(
        "search",
        {
            "query": query,
            "count": 3,
            "need_content": False,
        },
        api_key,
        30,
    )

    items = body.get("results")

    if not isinstance(items, list):
        raise ValueError("搜索结果格式异常。")

    result = []
    seen = set()

    for item in items:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("url"), str)
        ):
            continue

        url = urldefrag(
            item["url"].strip()
        )[0]

        if (
            url.startswith(("http://", "https://"))
            and url not in seen
        ):
            seen.add(url)
            result.append({
                **item,
                "url": url,
            })

    return result


def show_error(error, api_key=""):
    message = (
        f"{type(error).__name__}：{error}"
    )

    if api_key:
        message = message.replace(
            api_key, "[密钥已隐藏]"
        )

    st.error(message[:800])


# ===== 页面初始化 =====

st.set_page_config(
    page_title="食品趋势研究助手",
    page_icon="📚",
    layout="wide",
)

st.title("食品趋势研究助手")
st.caption(
    "选择资料、提出问题，查看带出处的结论。"
    "每轮独立提问，答案由DeepSeek生成。"
)

if not BACKEND.is_file():
    st.error(
        "请把app.py放在code/C1目录，"
        "与01_langchain_example.py放在一起。"
    )
    st.stop()

revision = BACKEND.stat().st_mtime_ns

try:
    with st.spinner(
        "正在加载检索模型，首次打开需要等待……"
    ):
        (
            rag,
            tokenizer,
            splitter,
            embeddings,
            lock,
        ) = load_engine(revision)

except Exception as error:
    show_error(error)
    st.stop()

if (
    st.session_state.get("backend_revision")
    != revision
):
    st.session_state.update({
        "backend_revision": revision,
        "kb": None,
        "pending": None,
        "result": None,
    })


# ===== 侧栏：密钥与知识库 =====

with st.sidebar:
    st.header("资料与设置")

    entered_key = st.text_input(
        "DeepSeek API Key",
        type="password",
        key="session_api_key",
        help=(
            "留空时使用服务端环境变量；"
            "输入值只用于当前会话，不写入文件。"
        ),
    )

    api_key = (
        entered_key.strip()
        or (
            os.getenv("DEEPSEEK_API_KEY") or ""
        ).strip()
    )

    st.caption(
        "服务端密钥已配置"
        if os.getenv("DEEPSEEK_API_KEY")
        else "服务端未配置密钥，可在上方输入。"
    )

    if st.button("使用已有示例资料"):
        try:
            with st.spinner(
                "正在读取资料并建立索引……"
            ):
                kb = build_kb(
                    rag.load_local_documents(),
                    "已有示例资料",
                )

            st.session_state.update({
                "kb": kb,
                "pending": None,
                "result": None,
            })

        except Exception as error:
            show_error(error, api_key)

    uploaded_files = st.file_uploader(
        "或者上传自己的研究资料",
        type=["pdf", "md"],
        accept_multiple_files=True,
    )

    if st.button("使用上传资料建立知识库"):
        try:
            with st.spinner(
                "正在提取全文并建立索引……"
            ):
                kb = build_kb(
                    read_uploads(uploaded_files),
                    "上传资料",
                )

            st.session_state.update({
                "kb": kb,
                "pending": None,
                "result": None,
            })

        except Exception as error:
            show_error(error, api_key)

    st.caption(
        "上传库只用于当前会话；"
        "刷新页面或服务重启后可能需要重新上传。"
    )

    if st.button("清空当前问题和回答"):
        st.session_state.update({
            "pending": None,
            "result": None,
        })


kb = st.session_state["kb"]

if kb is None:
    st.info(
        "请先在左侧选择示例资料，"
        "或上传资料并建立知识库。"
    )
    st.stop()

with st.sidebar:
    st.success(
        f"当前知识库：{kb['label']}"
    )

    sources = {
        doc.metadata["source"]:
        doc.metadata.get(
            "filename",
            doc.metadata["source"],
        )
        for doc in kb["docs"]
    }

    for name in sources.values():
        st.write(f"• {name}")

    with st.expander("索引状态"):
        st.write(
            f"{len(sources)}份资料，"
            f"{kb['chunks']}个分块"
        )
        st.write(
            f"最长分块："
            f"{kb['maximum']} Token"
        )


# ===== 提问表单 =====

with st.form("research_form"):
    question = st.text_area(
        "研究问题",
        placeholder=(
            "例如：报告中有哪些面向特定人群的"
            "食品创新？请给出来源。"
        ),
    )

    mode_label = st.selectbox(
        "研究方式",
        list(MODE_LABELS),
    )

    keywords = st.text_input(
        "联网关键词或网址"
        "（仅联网补充时使用，可留空）"
    )

    submitted = st.form_submit_button(
        "开始研究"
    )


if submitted:
    st.session_state.update({
        "pending": None,
        "result": None,
    })

    question = question.strip()
    mode = MODE_LABELS[mode_label]

    try:
        if not api_key:
            raise ValueError(
                "请先在左侧输入DeepSeek API Key。"
            )

        if (
            not question
            or question.isdigit()
            or question.lower()
            in {"q", "quit", "exit"}
        ):
            raise ValueError(
                "请输入完整的研究问题。"
            )

        with lock:
            if (
                rag.token_count(
                    tokenizer, question
                ) > rag.EMBEDDING_LIMIT
            ):
                raise ValueError(
                    "问题过长，请缩短后重新提交。"
                )

        if mode != "3":
            with st.spinner(
                "正在检索并生成回答……"
            ):
                st.session_state["result"] = (
                    answer_question(
                        kb,
                        question,
                        mode,
                        api_key,
                    )
                )

        else:
            query = (
                keywords.strip()
                or question
            )

            if query.startswith(
                ("http://", "https://")
            ):
                with st.spinner(
                    "正在读取网页并生成回答……"
                ):
                    web_doc = (
                        rag.read_web_document(
                            query, api_key
                        )
                    )

                    st.session_state["result"] = (
                        answer_question(
                            kb,
                            question,
                            "3",
                            api_key,
                            web_doc,
                        )
                    )

            else:
                if (
                    query.isdigit()
                    or len(query) > 128
                ):
                    raise ValueError(
                        "请输入128个字符以内的"
                        "文字搜索关键词。"
                    )

                with st.spinner(
                    "正在搜索网页……"
                ):
                    results = search_candidates(
                        query, api_key
                    )

                if not results:
                    st.warning(
                        "未找到可读取的网页，"
                        "可修改关键词或选择普通检索。"
                    )
                else:
                    st.session_state["pending"] = {
                        "id": uuid4().hex,
                        "question": question,
                        "kb": kb,
                        "results": results,
                    }

    except Exception as error:
        show_error(error, api_key)


# ===== 联网候选选择 =====

pending = st.session_state["pending"]

if pending is not None:
    st.subheader("选择要读取的网页")
    st.write(
        "本次问题：",
        pending["question"],
    )
    st.caption(
        f"本次知识库："
        f"{pending['kb']['label']}。"
        "修改问题或知识库后，请重新提交。"
    )

    results = pending["results"]

    for index, item in enumerate(
        results, start=1
    ):
        st.write(
            f"{index}. "
            f"{item.get('title') or '未提供标题'}"
        )
        st.write(item["url"])
        st.caption(
            "搜索返回日期："
            f"{item.get('date') or '未提供'}"
        )

    selected = st.radio(
        "选择一篇资料",
        list(range(len(results))),
        format_func=lambda index: (
            f"{index + 1}. "
            f"{results[index].get('title') or '未提供标题'}"
        ),
        key=f"choice_{pending['id']}",
    )

    if st.button(
        "读取所选网页并回答",
        key=f"read_{pending['id']}",
    ):
        try:
            if not api_key:
                raise ValueError(
                    "请先在左侧输入"
                    "DeepSeek API Key。"
                )

            with st.spinner(
                "正在读取网页并生成回答……"
            ):
                web_doc = (
                    rag.read_web_document(
                        results[selected]["url"],
                        api_key,
                    )
                )

                result = answer_question(
                    pending["kb"],
                    pending["question"],
                    "3",
                    api_key,
                    web_doc,
                )

            st.session_state.update({
                "result": result,
                "pending": None,
            })

            st.rerun()

        except Exception as error:
            show_error(error, api_key)


# ===== 回答与证据 =====

result = st.session_state["result"]

if result is not None:
    st.subheader("研究结果")
    st.write(
        "问题：",
        result["question"],
    )
    st.markdown(result["answer"])

    refs = rag.pdf_refs(
        result["answer"],
        result["evidence"]
    )

    if refs:
        st.text(refs)

    if (
        result["requested_mode"] == "2"
        and result["mode"] == "1"
    ):
        st.info(
            "资料超过3份，"
            "本次已使用普通全库相关性检索。"
        )

    if result["truncated"]:
        st.warning(
            "回答达到输出长度上限，"
            "可缩小问题后重试。"
        )

    st.subheader("查看证据")

    for index, doc in enumerate(
        result["evidence"], start=1
    ):
        title = (
            doc.metadata.get("title")
            or Path(
                doc.metadata["source"]
            ).name
        )

        with st.expander(
            f"证据{index}｜{title}"
        ):
            st.text(
                evidence_header(doc, index)
            )
            st.text(doc.page_content)

            url = doc.metadata.get("url", "")

            if (
                isinstance(url, str)
                and url.startswith(
                    ("http://", "https://")
                )
            ):
                if (
                    doc.metadata.get("page")
                    is not None
                ):
                    url = (
                        urldefrag(url)[0]
                        + f"#page={doc.metadata['page']}"
                    )

                st.link_button(
                    "打开原文", url
                )

    with st.expander("运行信息"):
        st.write(
            f"知识库：{result['library']}；"
            f"实际资料数：{result['sources']}"
        )
        st.write(
            f"补全PDF页数："
            f"{result['expanded']}"
        )
        st.write(
            f"检索与生成："
            f"{result['seconds']:.2f}秒"
            "（不含搜索、网页读取和建库）"
        )
        st.write(
            f"输入Token："
            f"{result['input_tokens']}；"
            f"输出Token："
            f"{result['output_tokens']}"
        )