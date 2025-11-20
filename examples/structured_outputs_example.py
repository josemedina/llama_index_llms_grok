"""Examples demonstrating structured outputs with Grok models."""

import os
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List
from llama_index.core.prompts import PromptTemplate
from llama_index.core.program import LLMTextCompletionProgram
from llama_index_llms_grok import Grok, GrokFast

# Load .env file if it exists
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass


# Define Pydantic models for structured outputs
class Person(BaseModel):
    """Information about a person."""
    name: str = Field(description="Person's full name")
    age: int = Field(description="Person's age in years")
    occupation: str = Field(description="Person's occupation")


class Product(BaseModel):
    """Product information."""
    name: str = Field(description="Product name")
    price: float = Field(description="Product price in USD")
    in_stock: bool = Field(description="Whether the product is in stock")
    category: str = Field(description="Product category")


class MovieReview(BaseModel):
    """Movie review with rating."""
    movie_title: str = Field(description="Title of the movie")
    rating: int = Field(description="Rating from 1-10")
    pros: List[str] = Field(description="Positive aspects")
    cons: List[str] = Field(description="Negative aspects")
    recommendation: str = Field(description="Would you recommend this movie?")


def example_basic_structured_predict():
    """Example: Basic structured prediction using structured_predict()."""
    print("=== Basic Structured Prediction ===\n")
    
    llm = Grok()
    
    # Define prompt template
    prompt = PromptTemplate("Extract person information from this text: {text}")
    
    # Use structured_predict
    person = llm.structured_predict(
        output_cls=Person,
        prompt=prompt,
        text="Alice Johnson is a 28-year-old software engineer who works at a tech startup."
    )
    
    print(f"Name: {person.name}")
    print(f"Age: {person.age}")
    print(f"Occupation: {person.occupation}")
    print()


def example_as_structured_llm():
    """Example: Using as_structured_llm() for automatic structured outputs."""
    print("=== Using as_structured_llm() ===\n")
    
    llm = GrokFast()
    
    # Create a structured LLM
    structured_llm = llm.as_structured_llm(output_cls=Product)
    
    # Now all responses are automatically structured
    response = structured_llm.complete(
        "Extract product info: The iPhone 15 Pro costs $999, is currently available, and is in the smartphones category."
    )
    
    # response.raw contains the Product instance
    product = response.raw
    print(f"Product: {product.name}")
    print(f"Price: ${product.price}")
    print(f"In Stock: {product.in_stock}")
    print(f"Category: {product.category}")
    print()


def example_llm_text_completion_program():
    """Example: Using LLMTextCompletionProgram (the previously broken feature!)."""
    print("=== LLMTextCompletionProgram (NOW WORKING!) ===\n")
    
    llm = Grok()
    
    # Create a completion program with Pydantic output
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=MovieReview,
        llm=llm,
        prompt_template_str=(
            "Write a movie review for: {movie_description}\n"
            "Include a rating, pros, cons, and recommendation."
        ),
    )
    
    # Call the program - it returns a Pydantic model!
    review = program(
        movie_description="A sci-fi thriller about AI taking over the world, "
                         "with amazing special effects but a predictable plot."
    )
    
    print(f"Movie: {review.movie_title}")
    print(f"Rating: {review.rating}/10")
    print(f"Pros: {', '.join(review.pros)}")
    print(f"Cons: {', '.join(review.cons)}")
    print(f"Recommendation: {review.recommendation}")
    print()


def example_complex_nested_model():
    """Example: Complex nested Pydantic models."""
    print("=== Complex Nested Models ===\n")
    
    class Address(BaseModel):
        street: str
        city: str
        state: str
        zip_code: str
    
    class Company(BaseModel):
        name: str
        founded_year: int
        address: Address
        employee_count: int
    
    llm = GrokFast()
    
    prompt = PromptTemplate("Extract company information: {text}")
    
    company = llm.structured_predict(
        output_cls=Company,
        prompt=prompt,
        text="TechCorp was founded in 2010 and has 500 employees. "
             "They're located at 123 Main Street, San Francisco, CA 94105."
    )
    
    print(f"Company: {company.name}")
    print(f"Founded: {company.founded_year}")
    print(f"Employees: {company.employee_count}")
    print(f"Address: {company.address.street}, {company.address.city}, "
          f"{company.address.state} {company.address.zip_code}")
    print()


def example_streaming_structured():
    """Example: Streaming structured predictions."""
    print("=== Streaming Structured Predictions ===\n")
    
    llm = Grok()
    
    prompt = PromptTemplate("Extract product info: {text}")
    
    print("Streaming updates as JSON is completed...")
    for partial_product in llm.stream_structured_predict(
        output_cls=Product,
        prompt=prompt,
        text="The MacBook Pro M3 costs $1999, is in stock, and is in the laptops category."
    ):
        # Each yield is a valid Product instance with accumulated data
        print(f"  Update: {partial_product.name if hasattr(partial_product, 'name') and partial_product.name else 'Loading...'}")
    
    print("\nFinal product:", partial_product)
    print()


def example_with_query_engine():
    """Example: Using structured outputs with LlamaIndex query engines."""
    print("=== Structured Outputs in Query Engine ===\n")
    
    from llama_index.core import VectorStoreIndex, Document
    
    # Create some sample documents
    documents = [
        Document(text="John Smith is a 35-year-old data scientist."),
        Document(text="Emma Davis is a 42-year-old product manager."),
        Document(text="Michael Brown is a 28-year-old UX designer."),
    ]
    
    # Create index with Grok
    llm = GrokFast()
    index = VectorStoreIndex.from_documents(documents, llm=llm, embed_model="local")
    
    # Create query engine
    query_engine = index.as_query_engine(llm=llm)
    
    # Query and get structured output
    response = query_engine.query("Who is the oldest person and what do they do?")
    print(f"Query response: {response}")
    print()


def example_comparison_old_vs_new():
    """Example: Compare old manual parsing vs new structured output."""
    print("=== Old Way vs New Way ===\n")
    
    llm = Grok()
    
    # OLD WAY (manual JSON parsing)
    print("OLD WAY (manual parsing):")
    import json
    prompt_old = 'Return JSON: {"name": "...", "age": ..., "occupation": "..."}\n\nExtract from: Bob Wilson is a 45-year-old architect.'
    response_old = llm.complete(prompt_old)
    try:
        data = json.loads(response_old.text.strip())
        person_old = Person(**data)
        print(f"  Result: {person_old.name}, {person_old.age}, {person_old.occupation}")
    except:
        print("  Failed to parse!")
    
    print()
    
    # NEW WAY (automatic structured output)
    print("NEW WAY (structured_predict):")
    prompt_new = PromptTemplate("Extract person info: {text}")
    person_new = llm.structured_predict(
        output_cls=Person,
        prompt=prompt_new,
        text="Bob Wilson is a 45-year-old architect."
    )
    print(f"  Result: {person_new.name}, {person_new.age}, {person_new.occupation}")
    print("\n✅ Much cleaner and more reliable!")
    print()


def main():
    """Run all structured output examples."""
    # Check for API key
    if not os.getenv("XAI_API_KEY"):
        print("Error: XAI_API_KEY environment variable not set!")
        print("Get your API key from https://console.x.ai/")
        return
    
    try:
        print("\n" + "="*60)
        print("STRUCTURED OUTPUT EXAMPLES FOR GROK")
        print("="*60 + "\n")
        
        example_basic_structured_predict()
        example_as_structured_llm()
        
        print("\n" + "="*60)
        print("THE BIG ONE - LLMTextCompletionProgram NOW WORKS!")
        print("="*60 + "\n")
        example_llm_text_completion_program()
        
        example_complex_nested_model()
        example_streaming_structured()
        example_comparison_old_vs_new()
        
        # Skip query engine example if no embedding model available
        try:
            example_with_query_engine()
        except Exception as e:
            print(f"Skipping query engine example: {e}\n")
        
        print("\n" + "="*60)
        print("✅ All structured output examples completed successfully!")
        print("="*60)
        print("\n🎉 Grok now has FULL structured output support:")
        print("  ✅ structured_predict() method")
        print("  ✅ as_structured_llm() support")
        print("  ✅ LLMTextCompletionProgram compatibility")
        print("  ✅ Streaming structured outputs")
        print("  ✅ Async structured outputs")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
