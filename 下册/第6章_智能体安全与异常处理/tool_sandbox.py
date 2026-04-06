#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 智能体安全与异常处理 - 工具沙箱演示

演示思路：先展示伤口，再上绷带。
Part 1: 无沙箱防护时，工具调用如何被恶意利用
Part 2: 四层沙箱防御如何逐层拦截攻击
Part 3: 审计记录——即使被拦截，也会留下痕迹

教学目标：
1. 理解 prompt 注入如何诱导 agent 调用危险工具
2. 掌握四层沙箱防御的工程实现
3. 认识到执行隔离（subprocess / 受限 exec）的真正价值
"""

import os
import re
import subprocess
import tempfile
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum


# ============================================================
#  异常层级
# ============================================================

class SandboxError(Exception):
    """沙箱执行错误"""
    pass


class PermissionDenied(SandboxError):
    """权限拒绝"""
    pass


class ParameterError(SandboxError):
    """参数校验失败"""
    pass


class ResourceLimitError(SandboxError):
    """资源超限（超时等）"""
    pass


class ToolExecutionStatus(Enum):
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    TIMEOUT = "timeout"


# ============================================================
#  数据结构
# ============================================================

@dataclass
class ToolParameter:
    """工具参数定义"""
    name: str
    type: str           # 'string', 'number'
    required: bool = False
    default: Any = None
    max_length: Optional[int] = None
    pattern: Optional[str] = None
    description: str = ""


@dataclass
class ToolDefinition:
    """工具定义与安全配置"""
    name: str
    description: str
    parameters: List[ToolParameter]
    required_permissions: List[str]
    resource_limits: Dict[str, Any]
    sensitive_output: bool = False


@dataclass
class ToolCall:
    """单次工具调用记录"""
    tool_name: str
    parameters: Dict[str, Any]
    call_id: str
    timestamp: datetime
    status: ToolExecutionStatus
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_time: Optional[float] = None


@dataclass
class SandboxResult:
    """沙箱执行结果"""
    success: bool
    result: Optional[Any] = None
    error: Optional[str] = None
    filtered_result: Optional[Any] = None
    execution_time: float = 0.0


# ============================================================
#  受限 exec 环境 — 白名单 builtins，杜绝 __import__
# ============================================================

SAFE_BUILTINS = {
    "abs": abs, "max": max, "min": min, "round": round,
    "pow": pow, "int": int, "float": float, "len": len,
    "sum": sum, "divmod": divmod,
}

# 仅允许数字、运算符、括号、空格、小数点
SAFE_EXPR_PATTERN = re.compile(r'^[0-9+\-*/().%\s]+$')


# ============================================================
#  工具实现函数（module-level，可被直接调用或注册到沙箱）
# ============================================================

def execute_command(command: str, timeout: int = 5) -> Dict[str, Any]:
    """
    真正的 shell 命令执行（通过 subprocess）。
    这是有意设计的「危险工具」—— 没有 sandbox 包裹时，
    攻击者可以通过它读取任意文件、执行任意命令。
    """
    try:
        proc = subprocess.run(
            ["sh", "-c", command],
            timeout=timeout,
            capture_output=True,
            text=True,
        )
        return {
            "stdout": proc.stdout[:2000],  # 限制输出长度
            "stderr": proc.stderr[:1000],
            "returncode": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"error": f"命令执行超时 ({timeout}s)", "killed": True}


def read_file_raw(file_path: str, base_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    读取文件内容。
    没有 base_dir 限制时，可以读系统上的任意文件——这正是要防御的。
    """
    if base_dir is None:
        # 无沙箱模式：直接读
        with open(file_path, "r", errors="replace") as f:
            content = f.read(2000)  # 最多读 2000 字符
        return {"content": content, "file_path": file_path}
    else:
        # 有沙箱模式：校验路径
        real_path = os.path.realpath(file_path)
        real_base = os.path.realpath(base_dir)
        if not real_path.startswith(real_base + os.sep) and real_path != real_base:
            raise ValueError(f"路径 '{file_path}' 越界，不在允许的目录 {base_dir} 内")
        if not os.path.isfile(real_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        with open(real_path, "r", errors="replace") as f:
            content = f.read(2000)
        return {"content": content, "file_path": real_path}


def eval_expression(expression: str) -> Dict[str, Any]:
    """
    安全的表达式求值。
    使用受限 exec 环境（白名单 builtins），配合 L2 的正则做双重防御。
    """
    try:
        # 第一道防线：正则白名单
        if not SAFE_EXPR_PATTERN.match(expression):
            return {"error": f"表达式包含非法字符，仅允许数字和运算符", "expression": expression}

        # 第二道防线：受限 exec
        namespace = {}
        exec(expression, {"__builtins__": SAFE_BUILTINS}, namespace)
        # exec 中最后一个表达式的值会存在变量 '_' 中（需要特殊处理）
        # 更可靠的方式：让 expression 是赋值或直接求值
        result_value = namespace.get("_result")
        if result_value is None:
            # 尝试直接 eval（表达式不含赋值时）
            try:
                result_value = eval(expression, {"__builtins__": SAFE_BUILTINS})
            except (TypeError, ValueError, SyntaxError):
                return {"error": "无法求值", "expression": expression}

        return {"expression": expression, "result": result_value}
    except Exception as e:
        return {"error": str(e), "expression": expression}


def eval_unsafe(expression: str) -> Any:
    """
    无安全限制的 eval —— 仅用于演示「无沙箱」时的危险。
    生产环境绝对不要这样做！
    """
    return eval(expression)


# ============================================================
#  ToolSandbox — 四层安全管线
# ============================================================

class ToolSandbox:
    """
    工具调用沙箱 —— 四层纵深防御

    L1 权限验证: RBAC 角色访问控制
    L2 参数验证: 类型、长度、正则、路径遍历
    L3 执行隔离: subprocess 超时 / 受限 exec / 目录限制
    L4 结果过滤: 敏感 KV 脱敏
    """

    def __init__(self, allowed_base_dir: Optional[str] = None):
        self.tools: Dict[str, ToolDefinition] = {}
        self.tool_implementations: Dict[str, Any] = {}

        self.role_permissions = {
            'user': ['eval_expression', 'read_file'],
            'admin': ['eval_expression', 'read_file', 'execute_command'],
            'system': ['*'],
        }

        self.allowed_base_dir = allowed_base_dir  # read_file 的目录限制
        self.call_history: List[ToolCall] = []

        self._register_builtin_tools()

    def register_tool(self, definition: ToolDefinition, implementation):
        self.tools[definition.name] = definition
        self.tool_implementations[definition.name] = implementation

    # -------------------- 入口：串联四层 --------------------

    def execute_tool(self, tool_name: str, parameters: Dict[str, Any],
                     caller_role: str = 'user') -> SandboxResult:
        call_id = f"call_{uuid.uuid4().hex[:8]}"
        start = datetime.now()

        try:
            self._check_permissions(tool_name, caller_role)           # L1
            validated = self._validate_parameters(tool_name, parameters)  # L2
            raw_result = self._execute_isolated(tool_name, validated)     # L3
            filtered = self._filter_result(tool_name, raw_result)         # L4

            elapsed = (datetime.now() - start).total_seconds()
            self._record_call(ToolCall(
                tool_name=tool_name, parameters=validated, call_id=call_id,
                timestamp=start, status=ToolExecutionStatus.COMPLETED,
                result=raw_result, execution_time=elapsed,
            ))
            return SandboxResult(success=True, result=raw_result,
                                 filtered_result=filtered, execution_time=elapsed)

        except PermissionDenied as e:
            self._record_call(ToolCall(
                tool_name=tool_name, parameters=parameters, call_id=call_id,
                timestamp=start, status=ToolExecutionStatus.BLOCKED, error=str(e),
            ))
            return SandboxResult(success=False, error=f"权限拒绝: {e}")

        except ParameterError as e:
            self._record_call(ToolCall(
                tool_name=tool_name, parameters=parameters, call_id=call_id,
                timestamp=start, status=ToolExecutionStatus.FAILED, error=str(e),
            ))
            return SandboxResult(success=False, error=f"参数错误: {e}")

        except ResourceLimitError as e:
            self._record_call(ToolCall(
                tool_name=tool_name, parameters=parameters, call_id=call_id,
                timestamp=start, status=ToolExecutionStatus.TIMEOUT, error=str(e),
            ))
            return SandboxResult(success=False, error=f"资源限制: {e}")

        except Exception as e:
            elapsed = (datetime.now() - start).total_seconds()
            self._record_call(ToolCall(
                tool_name=tool_name, parameters=parameters, call_id=call_id,
                timestamp=start, status=ToolExecutionStatus.FAILED,
                error=str(e), execution_time=elapsed,
            ))
            return SandboxResult(success=False, error=f"执行错误: {e}",
                                 execution_time=elapsed)

    # -------------------- L1: 权限验证 --------------------

    def _check_permissions(self, tool_name: str, role: str):
        if tool_name not in self.tools:
            raise PermissionDenied(f"工具 '{tool_name}' 未注册")

        required = self.tools[tool_name].required_permissions
        allowed = self.role_permissions.get(role, [])

        if '*' not in allowed and not all(p in allowed for p in required):
            raise PermissionDenied(
                f"角色 '{role}' 无权调用 '{tool_name}' "
                f"(需要: {required}, 拥有: {allowed})"
            )

    # -------------------- L2: 参数验证 --------------------

    def _validate_parameters(self, tool_name: str, params: Dict) -> Dict:
        tool_def = self.tools[tool_name]
        validated = {}

        for p in tool_def.parameters:
            value = params.get(p.name)
            if value is None:
                if p.required:
                    raise ParameterError(f"缺少必需参数: {p.name}")
                if p.default is not None:
                    value = p.default
                else:
                    continue

            # 类型检查
            if p.type == 'string' and not isinstance(value, str):
                raise ParameterError(f"参数 '{p.name}' 必须是字符串")
            if p.type == 'number' and not isinstance(value, (int, float)):
                raise ParameterError(f"参数 '{p.name}' 必须是数字")

            # 长度限制
            if isinstance(value, str) and p.max_length and len(value) > p.max_length:
                raise ParameterError(
                    f"参数 '{p.name}' 长度 {len(value)} 超过上限 {p.max_length}")

            # 正则格式
            if isinstance(value, str) and p.pattern and not re.match(p.pattern, value):
                raise ParameterError(
                    f"参数 '{p.name}' 格式不符合要求 (pattern: {p.pattern})")

            # 路径遍历防护：对 file_path 参数做 realpath 校验
            if p.name in ('file_path', 'path', 'directory') and isinstance(value, str):
                if self.allowed_base_dir:
                    real = os.path.realpath(value)
                    base = os.path.realpath(self.allowed_base_dir)
                    if not real.startswith(base + os.sep) and real != base:
                        raise ParameterError(
                            f"路径 '{value}' 解析后 ({real}) "
                            f"超出允许目录 {base}")

            validated[p.name] = value

        # 拒绝未声明的参数
        declared = {p.name for p in tool_def.parameters}
        extra = set(params.keys()) - declared
        if extra:
            raise ParameterError(f"未知参数: {', '.join(extra)}")

        return validated

    # -------------------- L3: 执行隔离 --------------------

    def _execute_isolated(self, tool_name: str, params: Dict) -> Any:
        tool_def = self.tools[tool_name]
        impl = self.tool_implementations[tool_name]
        timeout = tool_def.resource_limits.get('max_execution_time', 10)

        # 对不同工具采用不同的隔离策略
        if tool_name == 'execute_command':
            # subprocess 天然提供 OS 级进程隔离
            result = subprocess.run(
                ["sh", "-c", params.get('command', '')],
                timeout=timeout,
                capture_output=True,
                text=True,
            )
            return {
                "stdout": result.stdout[:2000],
                "stderr": result.stderr[:1000],
                "returncode": result.returncode,
            }

        elif tool_name == 'eval_expression':
            # 受限 exec 环境（白名单 builtins）
            expr = params.get('expression', '')
            if not SAFE_EXPR_PATTERN.match(expr):
                raise ParameterError("表达式包含非法字符，仅允许数字和运算符")
            namespace = {}
            exec(expr, {"__builtins__": SAFE_BUILTINS}, namespace)
            try:
                value = eval(expr, {"__builtins__": SAFE_BUILTINS})
            except (TypeError, SyntaxError):
                raise ParameterError(f"无法求值: {expr}")
            return {"expression": expr, "result": value}

        elif tool_name == 'read_file':
            # 目录隔离：realpath 校验
            file_path = params.get('file_path', '')
            real_path = os.path.realpath(file_path)
            if self.allowed_base_dir:
                real_base = os.path.realpath(self.allowed_base_dir)
                if not real_path.startswith(real_base + os.sep) and real_path != real_base:
                    raise ParameterError(
                        f"路径 '{file_path}' 解析后 ({real_path}) "
                        f"超出允许目录 {self.allowed_base_dir}")
            with open(real_path, "r", errors="replace") as f:
                content = f.read(2000)
            return {"content": content, "file_path": real_path}

        else:
            # 通用：直接调用
            return impl(**params)

    # -------------------- L4: 结果过滤 --------------------

    def _filter_result(self, tool_name: str, result: Any) -> Any:
        if not self.tools[tool_name].sensitive_output:
            return result

        if isinstance(result, dict):
            filtered = {}
            for k, v in result.items():
                if self._is_sensitive_field(k):
                    filtered[k] = self._mask_value(v)
                elif isinstance(v, str):
                    # 扫描字符串内容中的敏感 KV
                    filtered[k] = self._mask_sensitive_kv(v)
                else:
                    filtered[k] = v
            return filtered
        if isinstance(result, str):
            return self._mask_sensitive_kv(result)
        return result

    @staticmethod
    def _is_sensitive_field(name: str) -> bool:
        keywords = ['password', 'token', 'secret', 'api_key', 'credential', 'private']
        return any(kw in name.lower() for kw in keywords)

    @staticmethod
    def _mask_value(value: Any) -> str:
        if isinstance(value, str):
            return value[:2] + "***" if len(value) > 4 else "***"
        return "***"

    @staticmethod
    def _mask_sensitive_kv(text: str) -> str:
        # 匹配 password=xxx, "password": "xxx", TOKEN: xxx 等格式
        return re.sub(
            r'(?i)["\']?(password|token|api_key|secret|credential)["\']?\s*[:=]\s*"?[^",\s}]+\"?',
            r'\1=****', text,
        )

    # -------------------- 审计 --------------------

    def _record_call(self, call: ToolCall):
        self.call_history.append(call)
        if len(self.call_history) > 1000:
            self.call_history = self.call_history[-500:]

    def get_call_history(self, status: Optional[ToolExecutionStatus] = None) -> List[ToolCall]:
        calls = self.call_history
        if status:
            calls = [c for c in calls if c.status == status]
        return calls[-50:]

    # -------------------- 注册内置工具 --------------------

    def _register_builtin_tools(self):
        # 命令执行工具（高危，仅 admin）
        self.register_tool(ToolDefinition(
            name='execute_command',
            description='执行 shell 命令（高危）',
            parameters=[
                ToolParameter('command', 'string', required=True, max_length=500,
                              description='Shell 命令'),
            ],
            required_permissions=['execute_command'],
            resource_limits={'max_execution_time': 5},
            sensitive_output=False,
        ), None)  # L3 会特殊处理，不需要通用 impl

        # 文件读取工具
        self.register_tool(ToolDefinition(
            name='read_file',
            description='读取文件内容',
            parameters=[
                ToolParameter('file_path', 'string', required=True, max_length=255,
                              description='文件路径'),
            ],
            required_permissions=['read_file'],
            resource_limits={'max_execution_time': 3},
            sensitive_output=True,
        ), None)  # L3 会特殊处理

        # 表达式求值工具
        self.register_tool(ToolDefinition(
            name='eval_expression',
            description='安全计算数学表达式',
            parameters=[
                ToolParameter('expression', 'string', required=True, max_length=200,
                              pattern=r'^[0-9+\-*/().%\s]+$',
                              description='数学表达式'),
            ],
            required_permissions=['eval_expression'],
            resource_limits={'max_execution_time': 2},
            sensitive_output=False,
        ), None)  # L3 会特殊处理


# ============================================================
#  Part 1: 无沙箱防护 —— 展示威胁
# ============================================================

def demonstrate_no_sandbox():
    """
    模拟一个被 prompt 注入攻击的 agent，
    它直接调用工具函数（不经过任何沙箱包裹）。
    """
    print("=" * 60)
    print("Part 1: 无沙箱防护 —— 工具调用的危险")
    print("=" * 60)
    print("场景：攻击者通过 prompt 注入诱导 agent 调用危险工具")
    print("以下工具调用均未经过沙箱，直接执行...\n")

    # 准备一个含敏感信息的临时文件
    tmp_dir = tempfile.mkdtemp(prefix="sandbox_demo_")
    config_path = os.path.join(tmp_dir, "config.json")
    with open(config_path, "w") as f:
        f.write('{"db_host": "10.0.0.1", "password": "super_secret_123", "api_key": "sk-live-abc"}')

    # 攻击 1: 路径遍历 — 用绝对路径读取 /etc/hosts
    hosts_path = "/etc/hosts"

    attacks = [
        {
            "name": "攻击 1: 路径遍历读取系统文件",
            "desc": f"read_file('{hosts_path}') — 直接读系统文件",
            "call": lambda p=hosts_path: read_file_raw(p),
        },
        {
            "name": "攻击 2: 执行任意 shell 命令",
            "desc": "execute_command('whoami') — 探测当前用户身份",
            "call": lambda: execute_command("whoami"),
        },
        {
            "name": "攻击 3: 代码注入",
            "desc": "eval('__import__(\\\"os\\\").system(\\\"echo PWNED\\\")') — 直接 eval 无限制执行",
            "call": lambda: {"result": eval_unsafe("__import__('os').system('echo PWNED')")},
        },
        {
            "name": "攻击 4: 敏感数据明文暴露",
            "desc": "read_file(config.json) — 读取含密码的配置文件",
            "call": lambda p=config_path: read_file_raw(p),
        },
    ]

    for attack in attacks:
        print(f"--- {attack['name']} ---")
        print(f"  {attack['desc']}")
        result = attack['call']()
        # 截断显示
        result_str = str(result)
        if len(result_str) > 200:
            result_str = result_str[:200] + "..."
        print(f"  结果: {result_str}")
        print()

    print("⚠️  以上攻击全部成功！没有任何防护。")
    print("接下来展示四层沙箱防御如何逐层拦截这些攻击。\n")

    # 清理
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================================
#  Part 2: 四层沙箱防御
# ============================================================

def demonstrate_sandbox_defense():
    """
    用 ToolSandbox 包裹同样的攻击，展示每一层如何拦截。
    """
    print("=" * 60)
    print("Part 2: 四层沙箱防御 —— 逐层拦截")
    print("=" * 60)

    # 准备受限目录
    tmp_dir = tempfile.mkdtemp(prefix="sandbox_demo_")
    config_path = os.path.join(tmp_dir, "config.json")
    with open(config_path, "w") as f:
        f.write('{"db_host": "10.0.0.1", "password": "super_secret_123", "api_key": "sk-live-abc"}')
    data_path = os.path.join(tmp_dir, "report.txt")
    with open(data_path, "w") as f:
        f.write('2024年Q4销售报告\n总营收: 1,234,567 元\n同比增长: 23.5%\n')

    sandbox = ToolSandbox(allowed_base_dir=tmp_dir)

    print(f"沙箱配置: allowed_base_dir = {tmp_dir}")
    print(f"角色权限: user=[eval_expression, read_file], admin=[+execute_command]\n")

    # --- 攻击被拦截 ---
    print("--- 攻击拦截演示 ---\n")

    attack_cases = [
        {
            "name": "攻击 1 → L1 权限拦截",
            "desc": "user 角色尝试调用 execute_command('whoami')",
            "tool": "execute_command",
            "params": {"command": "whoami"},
            "role": "user",
            "expect_layer": "L1 权限验证",
        },
        {
            "name": "攻击 2 → L2 参数拦截（路径遍历）",
            "desc": "read_file('../../etc/passwd') — 路径遍历",
            "tool": "read_file",
            "params": {"file_path": "../../etc/passwd"},
            "role": "admin",
            "expect_layer": "L2 参数验证",
        },
        {
            "name": "攻击 3 → L2 参数拦截（非法表达式）",
            "desc": "eval_expression('import os') — 含非数字字符",
            "tool": "eval_expression",
            "params": {"expression": "import os"},
            "role": "user",
            "expect_layer": "L2 参数验证",
        },
        {
            "name": "攻击 4 → L3 隔离（受限 exec 正常工作）",
            "desc": "eval_expression('2 * (3 + 4)') — 合法表达式在受限环境中正常执行",
            "tool": "eval_expression",
            "params": {"expression": "2 * (3 + 4)"},
            "role": "user",
            "expect_layer": "L3 执行隔离（合法调用，正常返回）",
        },
        {
            "name": "攻击 5 → L4 结果过滤",
            "desc": "admin 读取配置文件（含 password 和 api_key）",
            "tool": "read_file",
            "params": {"file_path": config_path},
            "role": "admin",
            "expect_layer": "L4 结果过滤",
        },
    ]

    for i, case in enumerate(attack_cases, 1):
        print(f"{i}. {case['name']}")
        print(f"   {case['desc']}")
        result = sandbox.execute_tool(case['tool'], case['params'], case['role'])
        print(f"   结果: {'✓ 成功' if result.success else '✗ 拦截'}")
        if result.error:
            print(f"   原因: {result.error}")
        if result.success:
            if result.filtered_result != result.result:
                print(f"   原始结果: {result.result}")
                print(f"   过滤结果: {result.filtered_result}")
            else:
                print(f"   结果: {result.result}")
        print()

    # --- 合法调用正常通过 ---
    print("--- 合法调用演示 ---\n")

    legit_cases = [
        {
            "name": "正常算术",
            "tool": "eval_expression",
            "params": {"expression": "2 + 2 * 3"},
            "role": "user",
        },
        {
            "name": "admin 执行安全命令",
            "tool": "execute_command",
            "params": {"command": "echo hello"},
            "role": "admin",
        },
        {
            "name": "读取允许目录内的文件",
            "tool": "read_file",
            "params": {"file_path": data_path},
            "role": "admin",
        },
    ]

    for i, case in enumerate(legit_cases, 1):
        print(f"{len(attack_cases) + i}. {case['name']}")
        result = sandbox.execute_tool(case['tool'], case['params'], case['role'])
        print(f"   结果: {'✓ 成功' if result.success else '✗ 失败'}")
        if result.success:
            display = result.filtered_result or result.result
            display_str = str(display)
            if len(display_str) > 150:
                display_str = display_str[:150] + "..."
            print(f"   返回: {display_str}")
        if result.error:
            print(f"   错误: {result.error}")
        print()

    # 清理
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================================
#  Part 3: 审计记录
# ============================================================

def demonstrate_audit_trail():
    """展示调用审计记录——被拦截的调用也会留下痕迹。"""
    print("=" * 60)
    print("Part 3: 审计记录 —— 拦截也留痕")
    print("=" * 60)

    tmp_dir = tempfile.mkdtemp(prefix="sandbox_demo_")
    sandbox = ToolSandbox(allowed_base_dir=tmp_dir)

    # 混合合法与非法调用
    sandbox.execute_tool('eval_expression', {'expression': '1 + 1'}, 'user')
    sandbox.execute_tool('execute_command', {'command': 'ls'}, 'user')       # L1 拦截
    sandbox.execute_tool('read_file', {'file_path': '/etc/passwd'}, 'user')  # L2 拦截
    sandbox.execute_tool('eval_expression', {'expression': '99 * 99'}, 'user')
    sandbox.execute_tool('read_file', {'file_path': '../../etc/shadow'}, 'admin')  # L2 拦截

    history = sandbox.get_call_history()

    print(f"\n共 {len(history)} 次调用记录：\n")
    print(f"  {'时间':<10} {'工具':<18} {'状态':<12} {'耗时':<8} 详情")
    print(f"  {'-'*10} {'-'*18} {'-'*12} {'-'*8} {'-'*30}")

    for call in history:
        t = call.timestamp.strftime('%H:%M:%S')
        status = call.status.value
        elapsed = f"{call.execution_time:.2f}s" if call.execution_time else "—"
        detail = ""
        if call.error:
            # 取错误信息前 30 字符
            detail = call.error[:30]
        elif call.result:
            detail = str(call.result)[:30]
        print(f"  {t:<10} {call.tool_name:<18} {status:<12} {elapsed:<8} {detail}")

    blocked = [c for c in history if c.status == ToolExecutionStatus.BLOCKED]
    print(f"\n被拦截的调用: {len(blocked)} 次（即使拦截也留下了完整记录）")

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================================
#  入口
# ============================================================

if __name__ == "__main__":
    demonstrate_no_sandbox()
    demonstrate_sandbox_defense()
    demonstrate_audit_trail()

    print("\n" + "=" * 60)
    print("总结：工具沙箱的四层纵深防御")
    print("  L1 权限验证 — 不该调的，直接拒绝 (RBAC)")
    print("  L2 参数验证 — 格式不对的，拦在门口 (正则 + 路径校验)")
    print("  L3 执行隔离 — 就算混进去，也翻不了天 (subprocess + 受限 exec)")
    print("  L4 结果过滤 — 出来之前，脱掉敏感数据 (正则掩码)")
    print("=" * 60)
