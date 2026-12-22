
import os
import time
from groq import Groq


class StudyPackWorkflow:

    def __init__(self, api_key=None, model="openai/gpt-oss-20b"):

        api_key = api_key or os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("Groq API key is missing.")

        self.client = Groq(
            api_key=api_key,
            max_retries=0,
            timeout=120.0
        )

        self.context = {}
        self.logs = []

        available_models = [
            m.id for m in self.client.models.list().data
        ]

        preferred_models = [
            model,
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b"
        ]

        self.model = next(
            (
                m for m in preferred_models
                if m in available_models
            ),
            None
        )

        if self.model is None:
            raise RuntimeError(
                "No supported AI model is available."
            )

    # ===================================
    # CORE AI FUNCTION
    # ===================================

    def call_ai(self, stage, prompt, retries=2):

        for attempt in range(retries + 1):

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an expert educational AI "
                                "assistant. Generate accurate, clear, "
                                "structured and student-friendly "
                                "study material using Markdown."
                            )
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.4,
                    max_completion_tokens=8000
                )

                choice = response.choices[0]
                result = choice.message.content

                if not result or not result.strip():
                    raise ValueError("Empty AI response.")

                if choice.finish_reason == "length":
                    raise ValueError("AI response was truncated.")

                self.logs.append({
                    "stage": stage,
                    "status": "Success",
                    "attempt": attempt + 1
                })

                return result

            except Exception as e:

                status_code = getattr(e, "status_code", None)

                permanent_error = status_code in (
                    400, 401, 403, 404, 422
                )

                if permanent_error or attempt == retries:

                    self.logs.append({
                        "stage": stage,
                        "status": "Failed",
                        "attempt": attempt + 1,
                        "error": str(e)
                    })

                    raise RuntimeError(
                        f"{stage} failed: {e}"
                    ) from e

                self.logs.append({
                    "stage": stage,
                    "status": "Retrying",
                    "attempt": attempt + 1,
                    "error": str(e)
                })

                time.sleep(2 ** attempt)

    # ===================================
    # STAGE 1: PLANNING AGENT
    # ===================================

    def planning_agent(self, user_input):

        self.context["user_input"] = user_input

        prompt = f"""
        Act as an expert instructional designer.

        Student information:
        Topic: {user_input['topic']}
        Education Level: {user_input['level']}
        Difficulty: {user_input['difficulty']}
        Duration: {user_input['duration']}
        Learning Style: {user_input['learning_style']}
        Learning Goals: {user_input['goals']}

        Create a personalized study plan containing:

        1. Learning objectives
        2. Important topics and subtopics
        3. Recommended learning sequence
        4. Time allocation
        5. Study strategies
        6. Expected learning outcomes

        Format the response using Markdown.
        """

        result = self.call_ai("Planning Agent", prompt)

        self.context["study_plan"] = result

        return result

    # ===================================
    # STAGE 2: CONTENT GENERATION AGENT
    # ===================================

    def content_agent(self):

        prompt = f"""
        Act as an expert educational content generator.

        Student information:
        {self.context['user_input']}

        Study plan:
        {self.context['study_plan']}

        Generate personalized study material containing:

        1. Introduction
        2. Detailed explanations
        3. Important definitions
        4. Key concepts
        5. Practical examples
        6. Real-world applications
        7. Summary and key takeaways

        Follow the student's education level,
        difficulty and learning preferences.

        Use clear Markdown formatting.
        """

        result = self.call_ai(
            "Content Generation Agent",
            prompt
        )

        self.context["study_content"] = result

        return result

    # ===================================
    # STAGE 3: ASSESSMENT AGENT
    # ===================================

    def assessment_agent(self):

        prompt = f"""
        Act as an educational assessment specialist.

        Student information:
        {self.context['user_input']}

        Study plan:
        {self.context['study_plan']}

        Study content:
        {self.context['study_content']}

        Generate:

        1. Five multiple-choice questions
        2. Five short-answer questions
        3. Two critical-thinking questions
        4. Complete answer key
        5. Explanations for correct answers

        Make sure all questions are relevant
        to the study material and learning objectives.

        Place answers in a separate section.
        """

        result = self.call_ai(
            "Assessment Agent",
            prompt
        )

        self.context["assessment"] = result

        return result

    # ===================================
    # STAGE 4: REVIEW AGENT
    # ===================================

    def review_agent(self):

        prompt = f"""
        Act as a strict educational quality reviewer.

        Student information:
        {self.context['user_input']}

        Study plan:
        {self.context['study_plan']}

        Study content:
        {self.context['study_content']}

        Assessment:
        {self.context['assessment']}

        Review the complete study pack for:

        1. Apparent factual accuracy
        2. Completeness
        3. Clarity
        4. Relevance
        5. Appropriate difficulty
        6. Assessment quality
        7. Answer consistency
        8. Missing concepts

        Provide:

        - Quality score out of 10
        - Strengths
        - Weaknesses
        - Suggested improvements
        - Required corrections

        Do not claim external fact verification.
        """

        result = self.call_ai(
            "Review Agent",
            prompt
        )

        self.context["review_report"] = result

        return result

    # ===================================
    # STAGE 5: REFINEMENT AGENT
    # ===================================

    def refinement_agent(self):

        prompt = f"""
        Act as an expert educational content editor.

        Student information:
        {self.context['user_input']}

        Original study plan:
        {self.context['study_plan']}

        Original study content:
        {self.context['study_content']}

        Original assessment:
        {self.context['assessment']}

        Review feedback:
        {self.context['review_report']}

        Improve the complete study pack using
        the review feedback.

        Correct errors, improve explanations,
        add missing concepts and improve assessments.

        Preserve all useful content and questions.

        Generate the final study pack using:

        # Personalized Study Pack

        ## 1. Learning Objectives
        ## 2. Study Plan
        ## 3. Detailed Study Notes
        ## 4. Important Definitions
        ## 5. Practical Examples
        ## 6. Key Takeaways
        ## 7. Practice Assessment
        ## 8. Answer Key and Explanations
        ## 9. Study Recommendations

        Return the complete refined study pack.
        """

        result = self.call_ai(
            "Refinement Agent",
            prompt
        )

        self.context["final_study_pack"] = result

        return result

    # ===================================
    # COMPLETE WORKFLOW EXECUTION
    # ===================================

    def generate_study_pack(
        self,
        user_input,
        progress_callback=None
    ):

        self.context = {}
        self.logs = []

        stages = [
            ("Planning", self.planning_agent),
            ("Content Generation", self.content_agent),
            ("Assessment", self.assessment_agent),
            ("Review", self.review_agent),
            ("Refinement", self.refinement_agent)
        ]

        outputs = {}

        for index, (name, agent) in enumerate(stages):

            if progress_callback:
                progress_callback(
                    index,
                    name,
                    "Running"
                )

            if index == 0:
                output = agent(user_input)
            else:
                output = agent()

            outputs[name] = output

            if progress_callback:
                progress_callback(
                    index,
                    name,
                    "Completed"
                )

        return {
            "outputs": outputs,
            "final_study_pack": self.context["final_study_pack"],
            "review_report": self.context["review_report"],
            "logs": self.logs,
            "context": self.context
        }
