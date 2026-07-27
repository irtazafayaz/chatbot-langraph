from pathlib import Path

import streamlit as st

from src.ui_common import apply_shared_styling, render_header
from src.blog_agent import generate_blog_post, list_blog_posts
from src.logger import logger

apply_shared_styling()
render_header("Blog Generator", "Generate a technical blog post from a topic.")

if "blog_current_result" not in st.session_state:
    st.session_state.blog_current_result = None  # {"title": str, "content": str, "path": str}

with st.sidebar:
    st.markdown("### Past Posts")

    posts = list_blog_posts()
    if posts:
        for post_path in posts:
            label = post_path.stem.replace("_", " ").title()
            if st.button(label, key=f"blog_open_{post_path.name}", use_container_width=True):
                st.session_state.blog_current_result = {
                    "title": label,
                    "content": post_path.read_text(encoding="utf-8"),
                    "path": str(post_path),
                }
                st.rerun()
    else:
        st.caption("No posts generated yet.")

    st.markdown("---")
    st.markdown('<div class="sidebar-footer">LangGraph · Groq · Cerebras fallback</div>', unsafe_allow_html=True)

topic = st.text_input("Blog topic", placeholder="e.g. Write a blog on Self Attention", key="blog_topic")
generate_clicked = st.button("Generate", type="primary", key="blog_generate")

if generate_clicked and topic.strip():
    total_sections = None
    sections_done = 0
    final_md = None
    filepath = None

    with st.status("Generating blog post...", expanded=True) as status:
        try:
            for update in generate_blog_post(topic.strip()):
                if "orchestrator" in update:
                    plan = update["orchestrator"]["plan"]
                    total_sections = len(plan.tasks)
                    section_titles = ", ".join(task.title for task in plan.tasks)
                    status.write(f"**{plan.blog_title}** - {total_sections} sections planned: {section_titles}")
                elif "worker" in update:
                    sections_done += 1
                    section_md = update["worker"]["sections"][0]
                    heading_line = section_md.splitlines()[0] if section_md else ""
                    section_title = heading_line.lstrip("#").strip() or f"section {sections_done}"
                    progress = f" ({sections_done} of {total_sections})" if total_sections else ""
                    status.write(f"Completed: {section_title}{progress}")
                elif "reducer" in update:
                    final_md = update["reducer"]["final"]
                    filepath = update["reducer"]["filepath"]
                    status.write("Assembling post...")
        except Exception as e:
            logger.exception("Blog generation failed")
            status.update(label="Failed", state="error")
            st.error(f"Blog generation failed: {e}")
        else:
            if filepath:
                status.update(label="Done!", state="complete")
                st.session_state.blog_current_result = {
                    "title": topic.strip(),
                    "content": final_md,
                    "path": filepath,
                }

result = st.session_state.blog_current_result
if result:
    st.markdown("---")
    st.markdown(result["content"])
    st.download_button(
        "Download as Markdown",
        data=result["content"],
        file_name=Path(result["path"]).name,
        mime="text/markdown",
        key="blog_download",
    )
