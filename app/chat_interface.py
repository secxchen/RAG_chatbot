import streamlit as st
from api_utils import get_api_response

def display_chat_interface():
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new user input
    if prompt := st.chat_input("Query:"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get API response
        with st.spinner("Generating response..."):
            response = get_api_response(prompt, st.session_state.session_id, st.session_state.model)

            if response:
                st.session_state.session_id = response.get('session_id')
                # 处理两种不同的响应格式
                answer_content = response.get('answer', 'No answer provided')
                rewrite_content = response.get('rewrite_query', 'No query rewrite')

                st.session_state.messages.append({"role": "assistant", "content": answer_content})

                with st.chat_message("assistant"):
                    st.markdown(answer_content)

                with st.expander("Details"):
                    # 只有当是知识库问答时才显示改写后的查询
                    if st.session_state.chat_mode == "知识库问答":
                        st.subheader("Rewritten_query")
                        st.code(rewrite_content)
                        st.subheader("Generated Answer")
                        st.code(answer_content)
                        st.subheader("Model Used")
                        st.code(response.get('model'))
                        st.subheader("Original text fragment")
                        st.code(response.get('segment'))
                        st.subheader("Hallucination_detection")
                        st.code("检测通过" if response.get('Hallucination_detection') == 'yes' else "检测未通过")
                        st.subheader("Final_context")
                        st.code(response.get('finalcontext'))
            else:
                st.error("Failed to get a response from the API. Please try again.")
