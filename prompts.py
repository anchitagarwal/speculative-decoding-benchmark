"""
Prompt bank for speculative decoding benchmark.
Three categories designed to test different acceptance rate profiles:
  - FACTUAL:   short, predictable completions → high acceptance rate expected
  - REASONING: multi-step logic → medium acceptance rate expected
  - CODE:       structured syntax → high acceptance rate expected (per MTP benchmarks)
"""

FACTUAL = [
    "What is the capital of France?",
    "Who wrote the theory of relativity?",
    "What is the boiling point of water in Celsius?",
    "How many planets are in the solar system?",
    "What year did World War II end?",
    "What is the chemical symbol for gold?",
    "Who painted the Mona Lisa?",
    "What is the speed of light in meters per second?",
    "What is the largest ocean on Earth?",
    "What is the powerhouse of the cell?",
    "How many bones are in the adult human body?",
    "What is the tallest mountain in the world?",
    "Who invented the telephone?",
    "What is the atomic number of carbon?",
    "What language has the most native speakers in the world?",
    "What is the square root of 144?",
    "What is the currency of Japan?",
    "How many continents are on Earth?",
    "What is the largest planet in the solar system?",
    "Who was the first person to walk on the moon?",
]

REASONING = [
    "If a train travels 60 mph for 2.5 hours, how far does it travel? Show your reasoning.",
    "A farmer has 17 sheep. All but 9 die. How many sheep does the farmer have? Explain.",
    "If you have a 3-gallon jug and a 5-gallon jug, how do you measure exactly 4 gallons? Walk through the steps.",
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Explain carefully.",
    "If today is Wednesday and the meeting is in 10 days, what day of the week is the meeting?",
    "A store sells apples for $0.50 each and oranges for $0.75 each. If I buy 4 apples and 3 oranges, how much do I spend?",
    "There are 3 boxes: one contains only apples, one contains only oranges, and one contains both. All labels are wrong. You can pick one fruit from one box. How do you label all boxes correctly?",
    "If a plane crashes on the border of the US and Canada, where do they bury the survivors?",
    "You have a 5x5 grid. How many squares of all sizes does it contain? Show your counting method.",
    "A clock shows 3:15. What is the angle between the hour and minute hands?",
    "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
    "Alice is twice as old as Bob was when Alice was as old as Bob is now. If Alice is 30, how old is Bob?",
    "A snail is at the bottom of a 10-foot well. Each day it climbs 3 feet and each night slides back 2 feet. How many days to escape?",
    "Three friends split a $30 restaurant bill. They each pay $10. The waiter realizes the bill was $25 and returns $5. Each friend takes $1 back and tips the waiter $2. Where did the missing dollar go?",
    "You have 8 balls, one slightly heavier. With a balance scale and only 2 weighings, how do you find the heavy ball?",
]

CODE = [
    "Write a Python function that returns the nth Fibonacci number using memoization.",
    "Write a Python function to check if a string is a palindrome.",
    "Write a Python function to find all prime numbers up to n using the Sieve of Eratosthenes.",
    "Write a Python class implementing a stack with push, pop, and peek methods.",
    "Write a Python function to flatten a nested list of arbitrary depth.",
    "Write a Python function to find the two numbers in a list that sum to a target value.",
    "Write a Python decorator that measures and prints the execution time of a function.",
    "Write a Python function to perform binary search on a sorted list.",
    "Write a Python function to implement merge sort.",
    "Write a Python context manager that times a block of code.",
    "Write a Python function to count word frequencies in a string and return the top 5.",
    "Write a Python function to convert a Roman numeral string to an integer.",
    "Write a Python generator that yields prime numbers indefinitely.",
    "Write a Python function to validate an email address using regex.",
    "Write a Python function that implements a least-recently-used (LRU) cache.",
    "Write a Python function to find the longest common subsequence of two strings.",
    "Write a Python function to serialize and deserialize a binary tree.",
    "Write a Python async function that fetches multiple URLs concurrently using aiohttp.",
    "Write a Python function to detect if a linked list has a cycle.",
    "Write a Python function to rotate a matrix 90 degrees clockwise in-place.",
]

CATEGORIES = {
    "factual": FACTUAL,
    "reasoning": REASONING,
    "code": CODE,
}
