#!/usr/bin/env python3
"""Command-line interface for testing the Deep RAG API."""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import requests
except ImportError:
    print("Error: requests library not found. Install it with: pip install requests")
    sys.exit(1)


class Colors:
    """ANSI color codes for terminal output."""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    MAGENTA = '\033[95m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def print_colored(text: str, color: str = Colors.RESET):
    """Print colored text."""
    print(f"{color}{text}{Colors.RESET}")


def print_header(text: str):
    """Print a header."""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'=' * 70}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{text}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'=' * 70}{Colors.RESET}\n")


def query_api(base_url: str, question: str, response_style: Optional[str] = None, 
              max_steps: Optional[int] = None, timeout: int = 300) -> dict:
    """Query the API synchronously."""
    url = f"{base_url}/api/v1/query"
    
    payload = {"question": question}
    if response_style:
        payload["response_style"] = response_style
    if max_steps:
        payload["max_steps"] = max_steps
    
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print_colored(f"Error: {e}", Colors.RED)
        if hasattr(e.response, 'text'):
            print_colored(f"Response: {e.response.text}", Colors.RED)
        sys.exit(1)


def stream_query_api(base_url: str, question: str, response_style: Optional[str] = None,
                     max_steps: Optional[int] = None, timeout: int = 300):
    """Query the API with streaming."""
    url = f"{base_url}/api/v1/query/stream"
    
    payload = {"question": question}
    if response_style:
        payload["response_style"] = response_style
    if max_steps:
        payload["max_steps"] = max_steps
    
    try:
        response = requests.post(url, json=payload, stream=True, timeout=timeout)
        response.raise_for_status()
        
        buffer = ""
        for line_bytes in response.iter_lines(decode_unicode=False):
            if not line_bytes:
                if buffer:
                    buffer = buffer.strip()
                    if buffer.startswith('data: '):
                        data_str = buffer[6:].strip()
                        
                        if data_str == '[DONE]':
                            print_colored("\n✓ Stream completed", Colors.GREEN)
                            break
                        
                        if data_str:
                            try:
                                chunk = json.loads(data_str)
                                chunk_type = chunk.get('type', 'unknown')
                                content = chunk.get('content', '')
                                step = chunk.get('step')
                                
                                # Color code by type
                                if chunk_type == 'plan':
                                    color = Colors.CYAN
                                    icon = '📋'
                                elif chunk_type == 'retrieval':
                                    color = Colors.BLUE
                                    icon = '🔍'
                                elif chunk_type == 'reflection':
                                    color = Colors.YELLOW
                                    icon = '💭'
                                elif chunk_type == 'answer':
                                    color = Colors.GREEN
                                    icon = '✅'
                                elif chunk_type == 'complete':
                                    color = Colors.GREEN
                                    icon = '✓'
                                elif chunk_type == 'error':
                                    color = Colors.RED
                                    icon = '✗'
                                else:
                                    color = Colors.RESET
                                    icon = '•'
                                
                                step_str = f" [Step {step}]" if step is not None else ""
                                print(f"{color}{icon} [{chunk_type.upper()}]{step_str}{Colors.RESET}")
                                
                                if content and chunk_type == 'answer':
                                    print(f"\n{Colors.BOLD}Answer:{Colors.RESET}")
                                    print(f"{content}\n")
                                elif content:
                                    preview = content[:150] + "..." if len(content) > 150 else content
                                    print(f"   {preview}\n")
                                
                            except json.JSONDecodeError:
                                pass
                    buffer = ""
                continue
            
            try:
                line_str = line_bytes.decode('utf-8')
            except UnicodeDecodeError:
                line_str = line_bytes.decode('utf-8', errors='replace')
            
            if line_str.startswith('data: '):
                buffer = line_str
            elif buffer:
                buffer += "\n" + line_str
            else:
                buffer = line_str
                
    except requests.exceptions.RequestException as e:
        print_colored(f"Error: {e}", Colors.RED)
        sys.exit(1)


def check_health(base_url: str) -> bool:
    """Check API health."""
    try:
        response = requests.get(f"{base_url}/health", timeout=10)
        response.raise_for_status()
        data = response.json()
        
        print_colored("✓ API is healthy", Colors.GREEN)
        print(f"  Status: {data.get('status')}")
        print(f"  Version: {data.get('version')}")
        return True
    except requests.exceptions.RequestException as e:
        print_colored(f"✗ API health check failed: {e}", Colors.RED)
        return False


def interactive_mode(base_url: str):
    """Interactive CLI mode."""
    print_header("Deep RAG API - Interactive Mode")
    print_colored("Type 'exit' or 'quit' to exit\n", Colors.YELLOW)
    
    while True:
        try:
            # Get question
            question = input(f"{Colors.CYAN}Question: {Colors.RESET}").strip()
            
            if question.lower() in ['exit', 'quit', 'q']:
                print_colored("\nGoodbye!", Colors.CYAN)
                break
            
            if not question:
                continue
            
            # Get response style
            print(f"\n{Colors.YELLOW}Response Style:{Colors.RESET}")
            print("  1. direct (default)")
            print("  2. socratic_a (guiding questions)")
            print("  3. socratic_b (answers as questions)")
            print("  4. socratic_c (step-by-step questions)")
            style_choice = input(f"{Colors.CYAN}Choose [1-4] (default: 1): {Colors.RESET}").strip()
            
            style_map = {
                '1': 'direct',
                '2': 'socratic_a',
                '3': 'socratic_b',
                '4': 'socratic_c'
            }
            response_style = style_map.get(style_choice, 'direct')
            
            # Get mode
            print(f"\n{Colors.YELLOW}Mode:{Colors.RESET}")
            print("  1. Synchronous (wait for complete answer)")
            print("  2. Streaming (real-time updates)")
            mode_choice = input(f"{Colors.CYAN}Choose [1-2] (default: 1): {Colors.RESET}").strip()
            
            print_header("Processing Query")
            
            if mode_choice == '2':
                stream_query_api(base_url, question, response_style=response_style)
            else:
                result = query_api(base_url, question, response_style=response_style)
                
                print_header("Answer")
                print(result.get('answer', ''))
                
                print(f"\n{Colors.BOLD}Metadata:{Colors.RESET}")
                print(f"  Steps taken: {result.get('steps_taken', 'N/A')}")
                print(f"  Processing time: {result.get('processing_time', 0):.2f}s")
            
            print()  # Empty line for spacing
            
        except KeyboardInterrupt:
            print_colored("\n\nInterrupted. Exiting...", Colors.YELLOW)
            break
        except EOFError:
            print_colored("\n\nExiting...", Colors.YELLOW)
            break


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Command-line interface for Deep RAG API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python scripts/cli.py

  # Single query
  python scripts/cli.py --question "What are green hydrogen costs?"

  # Query with Socratic mode
  python scripts/cli.py --question "What are green hydrogen costs?" --style socratic_a

  # Streaming query
  python scripts/cli.py --question "What are green hydrogen costs?" --stream

  # Check API health
  python scripts/cli.py --health

  # Custom API URL
  python scripts/cli.py --question "What are green hydrogen costs?" --url http://localhost:8000
        """
    )
    
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="API base URL (default: http://localhost:8000)"
    )
    
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        help="Question to ask"
    )
    
    parser.add_argument(
        "--style",
        "-s",
        type=str,
        choices=["direct", "socratic_a", "socratic_b", "socratic_c"],
        default="direct",
        help="Response style (default: direct)"
    )
    
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming mode"
    )
    
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Maximum reasoning steps"
    )
    
    parser.add_argument(
        "--health",
        action="store_true",
        help="Check API health and exit"
    )
    
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Start interactive mode"
    )
    
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored output"
    )
    
    args = parser.parse_args()
    
    # Disable colors if requested
    if args.no_color:
        for attr in dir(Colors):
            if not attr.startswith('_'):
                setattr(Colors, attr, '')
    
    base_url = args.url.rstrip('/')
    
    # Health check
    if args.health:
        check_health(base_url)
        sys.exit(0)
    
    # Interactive mode
    if args.interactive or not args.question:
        interactive_mode(base_url)
        sys.exit(0)
    
    # Single query mode
    print_header("Deep RAG API Query")
    print_colored(f"Question: {args.question}", Colors.CYAN)
    print_colored(f"Response Style: {args.style}", Colors.CYAN)
    if args.max_steps:
        print_colored(f"Max Steps: {args.max_steps}", Colors.CYAN)
    print()
    
    if args.stream:
        stream_query_api(
            base_url,
            args.question,
            response_style=args.style,
            max_steps=args.max_steps
        )
    else:
        result = query_api(
            base_url,
            args.question,
            response_style=args.style,
            max_steps=args.max_steps
        )
        
        print_header("Answer")
        print(result.get('answer', ''))
        
        print(f"\n{Colors.BOLD}Metadata:{Colors.RESET}")
        print(f"  Steps taken: {result.get('steps_taken', 'N/A')}")
        print(f"  Processing time: {result.get('processing_time', 0):.2f}s")
        
        sources = result.get('sources')
        if sources:
            print(f"  Sources: {len(sources)}")


if __name__ == "__main__":
    main()


