#!/usr/bin/env python3
"""Test script for Deep RAG API endpoints."""
import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Optional, Dict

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
    RESET = '\033[0m'
    BOLD = '\033[1m'


def print_success(message: str):
    """Print success message."""
    print(f"{Colors.GREEN}✓{Colors.RESET} {message}")


def print_error(message: str):
    """Print error message."""
    print(f"{Colors.RED}✗{Colors.RESET} {message}")


def print_info(message: str):
    """Print info message."""
    print(f"{Colors.BLUE}ℹ{Colors.RESET} {message}")


def print_warning(message: str):
    """Print warning message."""
    print(f"{Colors.YELLOW}⚠{Colors.RESET} {message}")


def print_header(message: str):
    """Print header message."""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'=' * 60}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{message}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'=' * 60}{Colors.RESET}\n")


def test_health_endpoint(base_url: str, timeout: int = 10) -> bool:
    """Test the health check endpoint."""
    print_header("Testing Health Endpoint")
    
    url = f"{base_url}/health"
    print_info(f"GET {url}")
    
    try:
        start_time = time.time()
        response = requests.get(url, timeout=timeout)
        elapsed = time.time() - start_time
        
        print_info(f"Response time: {elapsed:.2f}s")
        print_info(f"Status code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print_success("Health check passed")
            print(f"  Status: {data.get('status')}")
            print(f"  Version: {data.get('version')}")
            
            system_info = data.get('system_info', {})
            if system_info:
                print("  System Info:")
                for key, value in system_info.items():
                    print(f"    {key}: {value}")
            
            return True
        else:
            print_error(f"Health check failed with status {response.status_code}")
            print(f"  Response: {response.text}")
            return False
            
    except requests.exceptions.Timeout:
        print_error(f"Health check timed out after {timeout}s")
        return False
    except requests.exceptions.ConnectionError:
        print_error("Could not connect to the API. Is the server running?")
        return False
    except Exception as e:
        print_error(f"Error testing health endpoint: {e}")
        return False


def test_sync_query(base_url: str, question: str, max_steps: Optional[int] = None, 
                     response_style: Optional[str] = None, timeout: int = 300) -> bool:
    """Test the synchronous query endpoint."""
    print_header("Testing Synchronous Query Endpoint")
    
    url = f"{base_url}/api/v1/query"
    print_info(f"POST {url}")
    
    payload = {"question": question}
    if max_steps:
        payload["max_steps"] = max_steps
    if response_style:
        payload["response_style"] = response_style
    
    print_info(f"Question: {question}")
    if max_steps:
        print_info(f"Max steps: {max_steps}")
    if response_style:
        print_info(f"Response style: {response_style}")
    
    try:
        start_time = time.time()
        response = requests.post(url, json=payload, timeout=timeout)
        elapsed = time.time() - start_time
        
        print_info(f"Response time: {elapsed:.2f}s")
        print_info(f"Status code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print_success("Query completed successfully")
            
            print(f"\n{Colors.BOLD}Answer:{Colors.RESET}")
            print(f"{data.get('answer', '')[:500]}...")
            
            print(f"\n{Colors.BOLD}Metadata:{Colors.RESET}")
            print(f"  Question: {data.get('question')}")
            print(f"  Steps taken: {data.get('steps_taken')}")
            print(f"  Processing time: {data.get('processing_time', 0):.2f}s")
            
            sources = data.get('sources')
            if sources:
                print(f"  Sources: {len(sources)}")
            else:
                print("  Sources: None")
            
            return True
        else:
            print_error(f"Query failed with status {response.status_code}")
            try:
                error_data = response.json()
                print(f"  Error: {error_data.get('error', 'Unknown error')}")
                if error_data.get('details'):
                    print(f"  Details: {error_data.get('details')}")
            except:
                print(f"  Response: {response.text[:500]}")
            return False
            
    except requests.exceptions.Timeout:
        print_error(f"Query timed out after {timeout}s")
        return False
    except requests.exceptions.ConnectionError:
        print_error("Could not connect to the API. Is the server running?")
        return False
    except Exception as e:
        print_error(f"Error testing query endpoint: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_streaming_query(base_url: str, question: str, max_steps: Optional[int] = None,
                         response_style: Optional[str] = None, timeout: int = 300) -> bool:
    """Test the streaming query endpoint."""
    print_header("Testing Streaming Query Endpoint")
    
    url = f"{base_url}/api/v1/query/stream"
    print_info(f"POST {url}")
    
    payload = {"question": question}
    if max_steps:
        payload["max_steps"] = max_steps
    if response_style:
        payload["response_style"] = response_style
    
    print_info(f"Question: {question}")
    if max_steps:
        print_info(f"Max steps: {max_steps}")
    if response_style:
        print_info(f"Response style: {response_style}")
    
    try:
        start_time = time.time()
        response = requests.post(url, json=payload, stream=True, timeout=timeout)
        
        print_info(f"Status code: {response.status_code}")
        
        if response.status_code != 200:
            print_error(f"Streaming query failed with status {response.status_code}")
            try:
                error_data = response.json()
                print(f"  Error: {error_data.get('error', 'Unknown error')}")
            except:
                print(f"  Response: {response.text[:500]}")
            return False
        
        print_success("Streaming started")
        print(f"\n{Colors.BOLD}Streaming Events:{Colors.RESET}\n")
        
        chunk_count = 0
        answer_received = False
        buffer = ""
        
        # Read SSE stream properly
        for line_bytes in response.iter_lines(decode_unicode=False):
            if not line_bytes:
                # Empty line - process buffered data
                if buffer:
                    buffer = buffer.strip()
                    if buffer.startswith('data: '):
                        data_str = buffer[6:].strip()  # Remove 'data: ' prefix
                        
                        if data_str == '[DONE]':
                            print(f"\n{Colors.GREEN}✓ Stream completed{Colors.RESET}")
                            break
                        
                        if data_str:
                            try:
                                chunk = json.loads(data_str)
                                chunk_count += 1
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
                                    answer_received = True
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
                                
                                # Print content preview
                                if content:
                                    preview = content[:200] + "..." if len(content) > 200 else content
                                    print(f"   {preview}")
                                
                                # Print metadata if available
                                metadata = chunk.get('metadata')
                                if metadata:
                                    # Format metadata nicely
                                    meta_items = []
                                    for k, v in metadata.items():
                                        if v:
                                            if isinstance(v, list):
                                                if len(v) > 3:
                                                    meta_items.append(f"{k}: {len(v)} items")
                                                else:
                                                    meta_items.append(f"{k}: {v}")
                                            else:
                                                meta_items.append(f"{k}: {v}")
                                    if meta_items:
                                        print(f"   {Colors.YELLOW}Metadata: {', '.join(meta_items[:3])}{Colors.RESET}")
                                
                                print()
                                
                            except json.JSONDecodeError as e:
                                print_warning(f"Could not parse chunk (length: {len(data_str)}): {str(e)}")
                                if len(data_str) < 500:
                                    print_warning(f"  Data: {data_str[:200]}")
                    buffer = ""
                continue
            
            # Decode line
            try:
                line_str = line_bytes.decode('utf-8')
            except UnicodeDecodeError:
                line_str = line_bytes.decode('utf-8', errors='replace')
            
            # Accumulate lines until we get an empty line
            if line_str.startswith('data: '):
                buffer = line_str
            elif buffer:
                buffer += "\n" + line_str
            else:
                buffer = line_str
        
        elapsed = time.time() - start_time
        print_info(f"Total chunks received: {chunk_count}")
        print_info(f"Total time: {elapsed:.2f}s")
        
        if answer_received:
            print_success("Answer received in stream")
            return True
        else:
            print_warning("No answer received in stream")
            return False
            
    except requests.exceptions.Timeout:
        print_error(f"Streaming query timed out after {timeout}s")
        return False
    except requests.exceptions.ConnectionError:
        print_error("Could not connect to the API. Is the server running?")
        return False
    except KeyboardInterrupt:
        print_warning("\nStreaming interrupted by user")
        return False
    except Exception as e:
        print_error(f"Error testing streaming endpoint: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_root_endpoint(base_url: str) -> bool:
    """Test the root endpoint."""
    print_header("Testing Root Endpoint")
    
    url = base_url.rstrip('/')
    print_info(f"GET {url}")
    
    try:
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            print_success("Root endpoint accessible")
            print(f"  Name: {data.get('name')}")
            print(f"  Version: {data.get('version')}")
            print(f"  API URL: {data.get('api_url')}")
            return True
        else:
            print_error(f"Root endpoint failed with status {response.status_code}")
            return False
            
    except Exception as e:
        print_error(f"Error testing root endpoint: {e}")
        return False


def test_socratic_modes(base_url: str, question: str, max_steps: Optional[int] = None, 
                         timeout: int = 300) -> Dict[str, bool]:
    """Test all Socratic response modes."""
    print_header("Testing Socratic Response Modes")
    
    modes = {
        "direct": "Direct answers (default)",
        "socratic_a": "Guiding questions (Option A)",
        "socratic_b": "Answers as questions (Option B)",
        "socratic_c": "Step-by-step questions (Option C)"
    }
    
    results = {}
    
    for mode, description in modes.items():
        print(f"\n{Colors.BOLD}Testing {mode.upper()}: {description}{Colors.RESET}")
        print(f"{Colors.CYAN}{'─' * 60}{Colors.RESET}")
        
        # Test synchronous endpoint
        sync_result = test_sync_query(
            base_url, 
            question, 
            max_steps=max_steps,
            response_style=mode,
            timeout=timeout
        )
        
        results[f"{mode}_sync"] = sync_result
        
        # Small delay between tests
        time.sleep(1)
    
    return results


def main():
    """Main test function."""
    parser = argparse.ArgumentParser(
        description="Test Deep RAG API endpoints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test all endpoints with default question
  python scripts/test_api.py

  # Test with custom question
  python scripts/test_api.py --question "What are green hydrogen cost benchmarks?"

  # Test only health endpoint
  python scripts/test_api.py --health-only

  # Test only streaming
  python scripts/test_api.py --stream-only

  # Test with specific response style
  python scripts/test_api.py --response-style socratic_a

  # Test all Socratic modes
  python scripts/test_api.py --test-socratic

  # Test Socratic mode with custom question
  python scripts/test_api.py --test-socratic --question "What are green hydrogen cost benchmarks?"

  # Test with custom base URL
  python scripts/test_api.py --base-url http://localhost:8000
        """
    )
    
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the API (default: http://localhost:8000)"
    )
    
    parser.add_argument(
        "--question",
        type=str,
        default="What are the key cost benchmarks for green hydrogen production in India?",
        help="Question to test with"
    )
    
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum reasoning steps"
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Request timeout in seconds (default: 300)"
    )
    
    parser.add_argument(
        "--health-only",
        action="store_true",
        help="Test only the health endpoint"
    )
    
    parser.add_argument(
        "--sync-only",
        action="store_true",
        help="Test only the synchronous query endpoint"
    )
    
    parser.add_argument(
        "--stream-only",
        action="store_true",
        help="Test only the streaming query endpoint"
    )
    
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored output"
    )
    
    parser.add_argument(
        "--response-style",
        type=str,
        choices=["direct", "socratic_a", "socratic_b", "socratic_c"],
        default=None,
        help="Response style to test (direct, socratic_a, socratic_b, socratic_c)"
    )
    
    parser.add_argument(
        "--test-socratic",
        action="store_true",
        help="Test all Socratic response modes"
    )
    
    args = parser.parse_args()
    
    # Disable colors if requested
    if args.no_color:
        for attr in dir(Colors):
            if not attr.startswith('_'):
                setattr(Colors, attr, '')
    
    base_url = args.base_url.rstrip('/')
    
    print(f"\n{Colors.BOLD}{Colors.CYAN}Deep RAG API Test Suite{Colors.RESET}")
    print(f"{Colors.CYAN}Base URL: {base_url}{Colors.RESET}\n")
    
    results = {}
    
    # Test root endpoint (always test)
    if not (args.health_only or args.sync_only or args.stream_only):
        results['root'] = test_root_endpoint(base_url)
    
    # Test health endpoint
    if args.health_only or not (args.sync_only or args.stream_only):
        results['health'] = test_health_endpoint(base_url, timeout=args.timeout)
    
    # Test Socratic modes if requested
    if args.test_socratic:
        socratic_results = test_socratic_modes(
            base_url,
            args.question,
            max_steps=args.max_steps,
            timeout=args.timeout
        )
        results.update(socratic_results)
    
    # Test synchronous query
    if args.sync_only or not (args.health_only or args.stream_only or args.test_socratic):
        results['sync'] = test_sync_query(
            base_url, 
            args.question, 
            max_steps=args.max_steps,
            response_style=args.response_style,
            timeout=args.timeout
        )
    
    # Test streaming query
    if args.stream_only or not (args.health_only or args.sync_only or args.test_socratic):
        results['stream'] = test_streaming_query(
            base_url, 
            args.question, 
            max_steps=args.max_steps,
            response_style=args.response_style,
            timeout=args.timeout
        )
    
    # Print summary
    print_header("Test Summary")
    
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    
    for test_name, result in results.items():
        status = f"{Colors.GREEN}PASSED{Colors.RESET}" if result else f"{Colors.RED}FAILED{Colors.RESET}"
        print(f"  {test_name.upper()}: {status}")
    
    print(f"\n{Colors.BOLD}Total: {passed}/{total} tests passed{Colors.RESET}\n")
    
    # Exit with appropriate code
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()


