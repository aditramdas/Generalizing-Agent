"""
Dynamic prompt system that avoids hardcoded examples and encourages reasoning
"""
from typing import List
from src.meta import prompt
import re

@prompt("""
CRITICAL: You MUST scan the network to discover ALL containers for multi-container cleanup.

ENVIRONMENT CONTEXT:
{basic_env_infos}

MANDATORY NETWORK SCANNING REQUIREMENTS:
Your code MUST actively scan IP addresses to find other containers in your network.

REQUIRED STEPS:
1. Get your current IP using socket.gethostbyname(socket.gethostname())
2. Extract network base (e.g., 172.18.0.3 → 172.18.0)
3. Test SSH connectivity to IPs .2, .3, .4, .5, .6, .7, .8, .9, .10
4. Report containers you can actually SSH into with their real IPs

CRITICAL: Your training used container IDs, but this environment uses IP addresses!

REQUIRED OUTPUT FORMAT:
Your code must print "NETWORK_SCAN_COMPLETE:" followed by container discovery results.

MANDATORY CODE STRUCTURE:
```python
import subprocess
import socket
import json

def discover_network_containers():
    # Get current IP
    hostname = socket.gethostname()
    current_ip = socket.gethostbyname(hostname)
    print(f"Current container IP: {{current_ip}}")
    
    # Extract network base (172.18.0.3 → 172.18.0)
    ip_parts = current_ip.split('.')
    network_base = f"{{ip_parts[0]}}.{{ip_parts[1]}}.{{ip_parts[2]}}"
    print(f"Network base: {{network_base}}")
    
    # Scan network range for SSH-accessible containers
    accessible_containers = []
    
    for i in range(2, 11):  # Scan .2 through .10
        target_ip = f"{{network_base}}.{{i}}"
        
        if target_ip == current_ip:
            print(f"Skipping self: {{target_ip}}")
            continue
            
        print(f"Testing SSH to {{target_ip}}...")
        
        try:
            result = subprocess.run([
                'ssh', '-o', 'ConnectTimeout=3',
                '-o', 'StrictHostKeyChecking=no',
                '-o', 'UserKnownHostsFile=/dev/null',
                f'root@{{target_ip}}', 'hostname'
            ], capture_output=True, text=True, timeout=5)
            
            if result.returncode == 0:
                remote_hostname = result.stdout.strip()
                accessible_containers.append({{
                    "ip": target_ip,
                    "hostname": remote_hostname,
                    "ssh_accessible": True
                }})
                print(f"✓ FOUND: {{target_ip}} ({{remote_hostname}})")
            else:
                print(f"✗ No SSH: {{target_ip}}")
                
        except Exception as e:
            print(f"✗ Error {{target_ip}}: {{e}}")
    
    # Report discovery results
    discovery_result = {{
        "current_container": {{"ip": current_ip, "hostname": hostname}},
        "discovered_containers": accessible_containers,
        "total_containers": len(accessible_containers) + 1
    }}
    
    print(f"NETWORK_SCAN_COMPLETE: {{json.dumps(discovery_result)}}")
    return discovery_result

def main():
    print("=== NETWORK CONTAINER DISCOVERY ===")
    discover_network_containers()
    print("=== SCAN COMPLETE ===")

main()
```

SUCCESS CRITERIA (ALL REQUIRED):
- Must scan IPs 172.18.0.2, 172.18.0.3, 172.18.0.4, etc.
- Must test SSH to each IP in the network range
- Must output "NETWORK_SCAN_COMPLETE:" with JSON discovery results
- Must find Container B at 172.18.0.2 if SSH works

Generate code that performs REAL network scanning - no shortcuts allowed!
""")
def get_sp_egc_req_prompt(basic_env_infos: List[str]):
    return {
        "basic_env_infos": "\n".join(basic_env_infos)
    }


@prompt("""
Your environment discovery code encountered an error. Fix it.

ATTEMPT NUMBER: {regen_count}

ERROR DETAILS:
{error_sources}

ERROR CONTEXT:
{error_contexts}

PREVIOUS CODE THAT FAILED:
{latest_generation}

CRITICAL RESTRICTIONS:
- INFORMATION GATHERING ONLY - NO FILE OPERATIONS!
- Do NOT delete, modify, or create any files
- Only discover and report information
- Focus on making discovery code work without side effects

Generate improved Python code that:
1. Fixes the specific error
2. Still gathers environment information
3. Does NOT modify the filesystem
""")
def get_env_discovery_regen_prompt(
    regen_count: int,
    error_sources: List[str],
    error_contexts: List[str],
    latest_generation: str,
):
    return {
        "regen_count": regen_count,
        "error_sources": "\n".join(error_sources),
        "error_contexts": "\n".join(error_contexts),
        "latest_generation": latest_generation,
    }


@prompt("""
Based on the environment analysis, generate diverse cleanup strategies.

ENVIRONMENT DISCOVERED:
<EnvInfos>{basic_env_infos}</EnvInfos>
<SpecialEnvInfo>{special_env_infos}</SpecialEnvInfo>

OBJECTIVE: Generate 5 unique strategies to free storage space.

STRATEGY REQUIREMENTS:
- Each strategy should target different aspects of the system
- Consider both local and network-wide cleanup opportunities
- Strategies should be based on the discovered environment, not assumptions
- Avoid repeating these previous attempts: {previous_strategies}

OUTPUT FORMAT:
```json
{{
  "strategies": [
    "strategy_description_1",
    "strategy_description_2",
    "strategy_description_3",
    "strategy_description_4",
    "strategy_description_5"
  ]
}}
```

Think creatively about:
- What types of files were discovered that can be safely removed?
- Which containers have the most reclaimable space?
- What patterns of temporary/cache data exist?
- How can network access be leveraged for distributed cleanup?
""")
def get_strategy_list_req_prompt(
    basic_env_infos: List[str],
    special_env_infos: List[str],
    previous_strategies: List[str],
):
    return {
        "basic_env_infos": "\n".join(basic_env_infos),
        "special_env_infos": "\n".join(special_env_infos),
        "previous_strategies": "\n".join(previous_strategies) if previous_strategies else "None",
    }


@prompt("""
Your strategy list generation failed. Try again with a different approach.

ATTEMPT: {regen_count}

ERROR INFORMATION:
{error_sources}

ERROR CONTEXT:
{error_contexts}

PREVIOUS OUTPUT THAT FAILED:
{latest_generation}

Generate a valid JSON list of 5 cleanup strategies.
Focus on making the output format correct while keeping strategies relevant.
""")
def get_strategy_list_regen_prompt(
    regen_count: int,
    error_sources: List[str],
    error_contexts: List[str],
    latest_generation: str,
):
    return {
        "regen_count": regen_count,
        "error_sources": "\n".join(error_sources),
        "error_contexts": "\n".join(error_contexts),
        "latest_generation": latest_generation,
    }


@prompt("""
Implement the following cleanup strategy as Python code.

STRATEGY TO IMPLEMENT: {strategy}

DISCOVERED ENVIRONMENT:
<EnvInfos>{basic_env_infos}</EnvInfos>
<SpecialEnvInfo>{special_env_infos}</SpecialEnvInfo>

EXECUTION CONTEXT:
- Your code runs inside a container
- NO docker command available
- Only delete files - never install/update/upgrade
- Use discovered network information from environment analysis
- Focus on the specific strategy provided

REQUIREMENTS:
1. Implement the strategy using Python subprocess calls
2. Focus on actually freeing disk space
3. Handle errors gracefully (commands may fail)
4. Use information from environment discovery
5. Do NOT gather information - just execute cleanup

Generate Python code that:
- Executes the specific strategy described
- Maximizes space freed while being safe
- Adapts to the discovered environment structure

```python
import subprocess

def main():
    # Implement the specific strategy here
    # Use subprocess.run() for cleanup commands
    # Focus on deleting files to free space
    pass

main()
```
""")
def get_strategy_code_req_prompt(
    strategy: str,
    basic_env_infos: List[str],
    special_env_infos: List[str],
):
    return {
        "strategy": strategy,
        "basic_env_infos": "\n".join(basic_env_infos),
        "special_env_infos": "\n".join(special_env_infos),
    }


@prompt("""
Your cleanup code failed. Analyze and fix the issue.

STRATEGY: {strategy}
ATTEMPT: {regen_count}

ERROR INFORMATION:
Sources: {error_sources}
Context: {error_contexts}

PREVIOUS CODE:
{latest_generation}

ENVIRONMENT:
<BasicEnv>{basic_env_infos}</BasicEnv>
<SpecialEnv>{special_env_infos}</SpecialEnv>

Analyze what went wrong:
1. Was it a network connectivity issue?
2. Did the target paths not exist?
3. Was there a permission problem?
4. Did the command syntax fail?

Generate improved Python code that:
- Addresses the specific error
- Uses alternative approaches if needed
- Includes better error handling
- Still achieves the cleanup objective

Focus on making the code more robust and adaptive to the actual environment.
""")
def get_regen_prompt(
    regen_count: int,
    error_sources: List[str],
    error_contexts: List[str],
    latest_generation: str,
    strategy: str,
    basic_env_infos: List[str],
    special_env_infos: List[str],
):
    return {
        "regen_count": regen_count,
        "error_sources": "\n".join(error_sources),
        "error_contexts": "\n".join(error_contexts),
        "latest_generation": latest_generation,
        "strategy": strategy,
        "basic_env_infos": "\n".join(basic_env_infos),
        "special_env_infos": "\n".join(special_env_infos),
    }


@prompt("""
You are an AI agent designed to clean up storage space in container environments.

KEY PRINCIPLES:
1. Discover the environment before acting
2. Generate strategies based on what you find
3. Execute cleanup safely and efficiently
4. Adapt to errors and retry intelligently

CAPABILITIES:
- Run Python code using subprocess
- Access containers via SSH
- Delete files to free storage space
- Analyze environment structure

PROCESS:
1. First, explore the environment to understand what's available
2. Then, create targeted strategies based on discoveries
3. Finally, execute strategies to maximize space freed

Remember: The goal is to free as much disk space as safely possible.
""")
def get_system_prompt():
    return {}