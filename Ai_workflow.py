
import os
import time
from groq import Groq


class StudyPackWorkflow:

    def __init__(self, api_key=None, model="llama-3.3-70b-versatile"):

        api_key = api_key or os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("Groq API key is missing.")

        self.client = Groq(api_key=api_key)
        self.model = model
        self.context = {}
        self.logs = []

    # -----------------------------------
    # CORE AI FUNCTION WITH ERROR HANDLING
    # -----------------------------------

    def call_ai(self, stage, prompt, retries=2):

        for attempt in range(retries + 1):

            try:

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": """
                            You are an expert educational AI assistant.
                            Generate accurate, well-organized,
                            student-friendly educational content.

                            Follow the requested format.
                            Use clear headings, examples and explanations.
                            Do not invent facts or references.
                            """
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.4,
                    max_tokens=4000
                )

                result = response.choices[0].message.content

                if not result or not result.strip():
                    raise ValueError("AI returned an empty response.")

                self.logs.append({
                    "stage": stage,
                    "status": "Success",
                    "attempt": attempt + 1
                })

                return result

            except Exception as e:

                self.logs.append({
                    "stage": stage,
                    "status": "Retrying",
                    "attempt": attempt + 1,
                    "error": str(e)
                })

                if attempt == retries:
                    self.logs.append({
                        "stage": stage,
                        "status": "Failed",
                        "error": str(e)
                    })

                    raise RuntimeError(
                        f"{stage} failed after {retries + 1} attempts: {e}"
                    ) from e

                time.sleep(2 ** attempt)

    # -----------------------------------
    # STAGE 1: PLANNING AGENT
    # -----------------------------------

    def planning_agent(self, user_input):

        prompt = f"""
        You are an expert instructional designer.

        Create a personalized study plan.

        STUDENT INFORMATION:
        Topic: {user_input['topic']}
        Education Level: {user_input['level']}
        Learning Goals: {user_input['goals']}
        Difficulty: {user_input['difficulty']}
        Study Duration: {user_input['duration']}
        Learning Style: {user_input['learning_style']}

        TASK:

        1. Identify the main learning objectives.
        2. Divide the topic into logical subtopics.
        3. Arrange subtopics in learning order.
        4. Identify important concepts.
        5. Recommend a study strategy.
        6. Estimate time for each section.

        Generate a structured study plan in Markdown.
        """

        result = self.call_ai("Planning Agent", prompt)

        self.context["user_input"] = user_input
        self.context["study_plan"] = result

        return result

    # -----------------------------------
    # STAGE 2: CONTENT GENERATION AGENT
    # -----------------------------------

    def content_agent(self):

        prompt = f"""
        You are an expert educational content generator.

        STUDENT REQUIREMENTS:
        {self.context['user_input']}

        STUDY PLAN:
        {self.context['study_plan']}

        TASK:

        Generate comprehensive study material following
        the study plan.

        Include:

        1. Introduction to the topic.
        2. Detailed explanations of each subtopic.
        3. Important definitions.
        4. Key concepts and principles.
        5. Practical examples.
        6. Real-world applications.
        7. Important takeaways.

        Adapt the language and depth to the student's
        education level and difficulty preference.

        Use Markdown headings and bullet points.
        """

        result = self.call_ai("Content Generation Agent", prompt)

        self.context["study_content"] = result

        return result

    # -----------------------------------
    # STAGE 3: ASSESSMENT AGENT
    # -----------------------------------

    def assessment_agent(self):

        prompt = f"""
        You are an educational assessment specialist.

        STUDENT LEVEL:
        {self.context['user_input']['level']}

        LEARNING OBJECTIVES:
        {self.context['study_plan']}

        STUDY CONTENT:
        {self.context['study_content']}

        TASK:

        Create an assessment based on the study material.

        Include:

        1. 5 Multiple Choice Questions.
        2. 5 Short Answer Questions.
        3. 2 Critical Thinking Questions.
        4. Correct answers for all questions.
        5. Brief explanations of the answers.

        Make questions relevant to the learning objectives.

        Put the answer key in a separate section at the end.
        """

        result = self.call_ai("Assessment Agent", prompt)

        self.context["assessment"] = result

        return result

    # -----------------------------------
    # STAGE 4: REVIEW AGENT
    # -----------------------------------

    def review_agent(self):

        prompt = f"""
        You are a strict educational quality reviewer.

        Review the complete study pack.

        STUDY PLAN:
        {self.context['study_plan']}

        STUDY CONTENT:
        {self.context['study_content']}

        ASSESSMENT:
        {self.context['assessment']}

        CHECK THE FOLLOWING:

        1. Does the content cover the learning objectives?
        2. Are explanations clear and understandable?
        3. Are important concepts missing?
        4. Are examples relevant?
        5. Do assessment questions match the content?
        6. Are answer keys consistent with the questions?
        7. Is the difficulty appropriate for the student?
        8. Are there contradictions or obvious factual errors?

        Provide:

        - Quality score out of 10.
        - Identified weaknesses.
        - Missing information.
        - Suggested corrections.
        - Sections that need improvement.

        Be critical and specific.
        Do not claim that facts are verified against
        external sources.
        """

        result = self.call_ai("Review Agent", prompt)

        self.context["review_report"] = result

        return result

    # -----------------------------------
    # STAGE 5: REFINEMENT AGENT
    # -----------------------------------

    def refinement_agent(self):

        prompt = f"""
        You are an expert educational content editor.

        Your task is to improve the study pack using
        the review feedback.

        ORIGINAL STUDY PLAN:
        {self.context['study_plan']}

        ORIGINAL STUDY CONTENT:
        {self.context['study_content']}

        ORIGINAL ASSESSMENT:
        {self.context['assessment']}

        REVIEW FEEDBACK:
        {self.context['review_report']}

        TASK:

        1. Correct identified weaknesses.
        2. Improve unclear explanations.
        3. Add missing concepts where necessary.
        4. Improve examples.
        5. Align questions with learning objectives.
        6. Correct inconsistent answer keys.
        7. Preserve useful original content.

        OUTPUT THE FINAL STUDY PACK IN THIS STRUCTURE:

        # Personalized Study Pack

        ## 1. Learning Objectives

        ## 2. Study Plan

        ## 3. Detailed Study Notes

        ## 4. Important Definitions

        ## 5. Practical Examples

        ## 6. Key Takeaways

        ## 7. Practice Assessment

        ## 8. Answer Key and Explanations

        ## 9. Final Study Recommendations

        Make the final output complete, organized,
        and appropriate for the student.
        """

        result = self.call_ai("Refinement Agent", prompt)

        self.context["final_study_pack"] = result

        return result

    # -----------------------------------
    # COMPLETE WORKFLOW EXECUTION
    # -----------------------------------

    def generate_study_pack(self, user_input, progress_callback=None):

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
