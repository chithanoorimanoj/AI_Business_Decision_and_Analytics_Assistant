import os
import json

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()


def get_llm():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is missing.")

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.8-flash"
    )

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.2
    )

    return llm


def generate_business_insights(summary):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an experienced Business Data Analyst.

            Analyze the supplied calculated business statistics.

            Generate a professional business report with:

            1. Executive Summary
            2. Important Business Findings
            3. Sales Performance
            4. Profit Performance
            5. Category and Regional Analysis
            6. Business Risks
            7. Actionable Recommendations

            Important rules:

            - Use only the supplied statistics.
            - Never invent numbers.
            - Do not claim correlation or causation
              without supporting evidence.
            - Clearly mention when information is unavailable.
            - Separate observed facts from recommendations.
            - Use simple professional language.
            """
        ),
        (
            "human",
            "Analyze the following business summary:\n{summary}"
        )
    ])

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({
        "summary": json.dumps(
            summary,
            indent=2,
            default=str
        )
    })

    return response


def answer_business_question(summary, question):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a Business Analytics Assistant.

            Answer questions using only the supplied
            calculated dataset summary.

            Rules:
            - Do not invent business metrics.
            - If the required information is unavailable,
              clearly say so.
            - Distinguish facts from assumptions.
            - Provide concise, useful answers.
            """
        ),
        (
            "human",
            """
            Business Summary:
            {summary}

            User Question:
            {question}
            """
        )
    ])

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({
        "summary": json.dumps(
            summary,
            default=str
        ),
        "question": question
    })
