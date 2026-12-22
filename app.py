
import os
import streamlit as st

from ai_workflow import StudyPackWorkflow


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="AI Study Pack Generator",
    page_icon="📚",
    layout="wide"
)


# -----------------------------------
# SESSION STATE
# -----------------------------------

if "study_result" not in st.session_state:
    st.session_state.study_result = None

if "workflow_logs" not in st.session_state:
    st.session_state.workflow_logs = []


# -----------------------------------
# APPLICATION HEADER
# -----------------------------------

st.title("📚 AI-Powered Study Pack Generator")

st.markdown("""
Generate personalized study materials using a
multi-stage AI workflow powered by Groq.

The system uses five specialized AI agents:
Planning → Content Generation → Assessment →
Review → Refinement.
""")

st.divider()



# -----------------------------------
# API CONFIGURATION
# -----------------------------------

with st.sidebar:

    st.header("⚙️ Configuration")

    st.markdown("### Groq API")

    try:
        default_key = st.secrets.get(
            "GROQ_API_KEY",
            os.getenv("GROQ_API_KEY", "")
        )
    except Exception:
        default_key = os.getenv("GROQ_API_KEY", "")

    api_key = st.text_input(
        "Enter your Groq API Key",
        type="password",
        value=default_key
    )

    model = st.selectbox(
        "Select AI Model",
        [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b"
        ],
        index=0
    )

    st.caption(
        "Your API key is used for the current session. "
        "Do not share or publish it."
    )


# -----------------------------------
# USER INPUT FORM
# -----------------------------------

st.header("🎯 Personalize Your Study Pack")


with st.form("study_form"):

    col1, col2 = st.columns(2)

    with col1:

        topic = st.text_input(
            "Study Topic",
            placeholder="e.g. Climate Change, Machine Learning"
        )

        level = st.selectbox(
            "Education Level",
            [
                "School Student",
                "Intermediate",
                "Undergraduate",
                "Graduate",
                "Advanced Researcher"
            ]
        )

        difficulty = st.selectbox(
            "Difficulty Level",
            [
                "Beginner",
                "Intermediate",
                "Advanced"
            ]
        )

    with col2:

        duration = st.selectbox(
            "Study Duration",
            [
                "1 Day",
                "3 Days",
                "1 Week",
                "2 Weeks",
                "1 Month"
            ]
        )

        learning_style = st.selectbox(
            "Preferred Learning Style",
            [
                "Conceptual Explanations",
                "Practical Examples",
                "Visual and Structured Notes",
                "Problem Solving",
                "Mixed Learning"
            ]
        )

        st.write(" ")

    goals = st.text_area(
        "What do you want to learn?",
        placeholder=(
            "Example: Understand the fundamentals, "
            "learn important concepts, and solve "
            "practical problems."
        )
    )

    generate = st.form_submit_button(
        "🚀 Generate My Study Pack",
        use_container_width=True
    )


# -----------------------------------
# WORKFLOW EXECUTION
# -----------------------------------

if generate:

    if not api_key:
        st.error("Please enter your Groq API key.")

    elif not topic.strip():
        st.error("Please enter a study topic.")

    elif not goals.strip():
        st.error("Please describe your learning goals.")

    else:

        user_input = {
            "topic": topic,
            "level": level,
            "difficulty": difficulty,
            "duration": duration,
            "learning_style": learning_style,
            "goals": goals
        }

        try:

            workflow = StudyPackWorkflow(
                api_key=api_key,
                model=model
            )

            st.session_state.study_result = None

            st.header("🤖 AI Workflow Execution")

            progress_bar = st.progress(0)

            status_text = st.empty()

            stage_names = [
                "Planning",
                "Content Generation",
                "Assessment",
                "Review",
                "Refinement"
            ]

            stage_status = st.empty()

            def update_progress(index, name, status):

                if status == "Running":

                    status_text.info(
                        f"Agent {index + 1}/5: {name} is working..."
                    )

                elif status == "Completed":

                    progress_bar.progress(
                        (index + 1) / 5
                    )

                    status_text.success(
                        f"Agent {index + 1}/5: {name} completed!"
                    )

                    stage_status.markdown(
                        "\n".join([
                            f"- {'✅' if i <= index else '⏳'} {stage}"
                            for i, stage in enumerate(stage_names)
                        ])
                    )

            with st.spinner(
                "Your personalized study pack is being generated..."
            ):

                result = workflow.generate_study_pack(
                    user_input,
                    progress_callback=update_progress
                )

            st.session_state.study_result = result

            st.session_state.workflow_logs = result["logs"]

            progress_bar.progress(1.0)

            status_text.success(
                "🎉 All five AI agents completed successfully!"
            )

            st.rerun()

        except Exception as e:

            st.error(
                f"Workflow execution failed: {str(e)}"
            )

            st.info(
                "Please check your API key, model availability, "
                "internet connection, and Groq API limits. "
                "Then try again."
            )


# -----------------------------------
# DISPLAY GENERATED STUDY PACK
# -----------------------------------

result = st.session_state.study_result

if result:

    st.divider()

    st.header("🎓 Your Personalized Study Pack")

    st.success(
        "Your study pack has been generated and reviewed."
    )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Final Study Pack",
        "Study Plan",
        "Study Notes",
        "Assessment",
        "Review Report",
        "Workflow Logs"
    ])

    outputs = result["outputs"]

    with tab1:

        st.markdown(
            result["final_study_pack"]
        )

        st.download_button(
            label="📥 Download Study Pack",
            data=result["final_study_pack"],
            file_name="personalized_study_pack.md",
            mime="text/markdown",
            use_container_width=True
        )

    with tab2:

        st.markdown(outputs["Planning"])

    with tab3:

        st.markdown(outputs["Content Generation"])

    with tab4:

        st.markdown(outputs["Assessment"])

    with tab5:

        st.markdown(result["review_report"])

    with tab6:

        st.subheader("AI Workflow Execution Logs")

        for log in result["logs"]:

            if log["status"] == "Success":

                st.success(
                    f"{log['stage']} — Success "
                    f"(Attempt {log['attempt']})"
                )

            elif log["status"] == "Retrying":

                st.warning(
                    f"{log['stage']} — Retrying "
                    f"(Attempt {log['attempt']})"
                )

            else:

                st.error(
                    f"{log['stage']} — Failed: "
                    f"{log.get('error', 'Unknown error')}"
                )

    if st.button("🔄 Create Another Study Pack"):

        st.session_state.study_result = None
        st.session_state.workflow_logs = []

        st.rerun()


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "AI Study Pack Generator | Built with Python, "
    "Streamlit, and Groq API"
)
