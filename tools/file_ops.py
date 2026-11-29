"""
file_ops.py — Slim registration and backward-compatible re-export facade for OSIA's modular tools.

Tool implementations live in focused modules inside `tools/` (at most 2 related tools per module),
backed by shared helpers in `tools/fs_common.py` and cancellation primitives in `tools/tool_cancel.py`.
"""

try:
    from tools.fs_common import (
        NOISY_DIRS,
        _should_skip_dir,
        get_global_search_roots,
        get_unmounted_partitions,
        _get_dir_summary,
        _resolve_with_user_fallbacks,
        _format_compact_size,
        _sanitize_md_cell,
        _norm_filename,
        _build_dir_index,
        _resolve_batch_source,
    )
    from tools.dir_ops import (
        ListDirectorySchema,
        CreateDirectorySchema,
        list_directory,
        create_directory,
    )
    from tools.search_ops import (
        FindFilesSchema,
        GrepFilesSchema,
        find_files,
        grep_files,
    )
    from tools.read_ops import ReadFileSchema, read_file
    from tools.write_ops import (
        WriteFileSchema,
        PatchFileSchema,
        write_file,
        patch_file,
    )
    from tools.move_copy_ops import (
        MoveFileSchema,
        CopyFileSchema,
        RenameFileSchema,
        move_file,
        copy_file,
        rename_file,
    )
    from tools.batch_transfer_ops import BatchMoveOrCopySchema, batch_move_or_copy
    from tools.delete_ops import (
        DeleteFileSchema,
        BatchDeleteFilesSchema,
        delete_file,
        batch_delete_files,
    )
    from tools.metadata_ops import (
        InspectFileMetadataSchema,
        _extract_single_file_metadata,
        inspect_file_metadata,
    )
    from tools.shell_ops import RunShellSchema, run_shell
    from tools.doc_memory_ops import (
        ListLibraryDocumentsSchema,
        SearchDocumentSchema,
        list_library_documents,
        search_document,
    )
    from tools.memory_ops import MemoryQuerySchema, memory_query
except ImportError:
    from fs_common import (  # type: ignore[import-not-found]
        NOISY_DIRS,
        _should_skip_dir,
        get_global_search_roots,
        get_unmounted_partitions,
        _get_dir_summary,
        _resolve_with_user_fallbacks,
        _format_compact_size,
        _sanitize_md_cell,
        _norm_filename,
        _build_dir_index,
        _resolve_batch_source,
    )
    from dir_ops import (  # type: ignore[import-not-found]
        ListDirectorySchema,
        CreateDirectorySchema,
        list_directory,
        create_directory,
    )
    from search_ops import (  # type: ignore[import-not-found]
        FindFilesSchema,
        GrepFilesSchema,
        find_files,
        grep_files,
    )
    from read_ops import ReadFileSchema, read_file  # type: ignore[import-not-found]
    from write_ops import (  # type: ignore[import-not-found]
        WriteFileSchema,
        PatchFileSchema,
        write_file,
        patch_file,
    )
    from move_copy_ops import (  # type: ignore[import-not-found]
        MoveFileSchema,
        CopyFileSchema,
        RenameFileSchema,
        move_file,
        copy_file,
        rename_file,
    )
    from batch_transfer_ops import BatchMoveOrCopySchema, batch_move_or_copy  # type: ignore[import-not-found]
    from delete_ops import (  # type: ignore[import-not-found]
        DeleteFileSchema,
        BatchDeleteFilesSchema,
        delete_file,
        batch_delete_files,
    )
    from metadata_ops import (  # type: ignore[import-not-found]
        InspectFileMetadataSchema,
        _extract_single_file_metadata,
        inspect_file_metadata,
    )
    from shell_ops import RunShellSchema, run_shell  # type: ignore[import-not-found]
    from doc_memory_ops import (  # type: ignore[import-not-found]
        ListLibraryDocumentsSchema,
        SearchDocumentSchema,
        list_library_documents,
        search_document,
    )
    from memory_ops import MemoryQuerySchema, memory_query  # type: ignore[import-not-found]


__all__ = [
    "NOISY_DIRS",
    "_should_skip_dir",
    "get_global_search_roots",
    "get_unmounted_partitions",
    "_get_dir_summary",
    "_resolve_with_user_fallbacks",
    "_format_compact_size",
    "_sanitize_md_cell",
    "_norm_filename",
    "_build_dir_index",
    "_resolve_batch_source",
    "_extract_single_file_metadata",
    "ListDirectorySchema",
    "FindFilesSchema",
    "ReadFileSchema",
    "MoveFileSchema",
    "CopyFileSchema",
    "RenameFileSchema",
    "DeleteFileSchema",
    "CreateDirectorySchema",
    "RunShellSchema",
    "ListLibraryDocumentsSchema",
    "SearchDocumentSchema",
    "GrepFilesSchema",
    "WriteFileSchema",
    "PatchFileSchema",
    "MemoryQuerySchema",
    "InspectFileMetadataSchema",
    "BatchMoveOrCopySchema",
    "BatchDeleteFilesSchema",
    "list_directory",
    "find_files",
    "read_file",
    "move_file",
    "copy_file",
    "rename_file",
    "delete_file",
    "create_directory",
    "run_shell",
    "list_library_documents",
    "search_document",
    "grep_files",
    "write_file",
    "patch_file",
    "memory_query",
    "inspect_file_metadata",
    "batch_move_or_copy",
    "batch_delete_files",
    "register_file_ops_tools",
]


# ── Registry Integration ───────────────────────────────────────────────────

def register_file_ops_tools(registry):
    """Registers all 17 file operation, batch, metadata, and retrieval tools into the given ToolRegistry instance."""
    registry.register(
        name="memory_query",
        description="Search past chats ONLY if needed context is missing from <long_term_memory>.",
        schema=MemoryQuerySchema,
        func=memory_query,
        is_destructive=False,
        domain="core",
        parameter_aliases={
            "q": "query",
            "search": "query",
            "topic": "query",
            "hours": "hours_ago",
            "last_hours": "hours_ago",
            "time_window": "hours_ago",
            "from_date": "start_date",
            "after": "start_date",
            "since": "start_date",
            "to_date": "end_date",
            "before": "end_date",
            "until": "end_date",
        },
    )
    registry.register(
        name="list_library_documents",
        description="List and filter documents in library database by filename or hash.",
        schema=ListLibraryDocumentsSchema,
        func=list_library_documents,
        is_destructive=False,
        domain="doc_rag",
        parameter_aliases={"q": "query", "search": "query", "filter": "query", "max_results": "limit"},
    )
    registry.register(
        name="search_document",
        description="Hybrid vector and keyword search inside an indexed library document.",
        schema=SearchDocumentSchema,
        func=search_document,
        is_destructive=False,
        domain="doc_rag",
        parameter_aliases={
            "q": "query",
            "doc": "file_hash",
            "document": "file_hash",
            "doc_id": "file_hash",
            "hash": "file_hash",
            "filename": "file_hash",
            "path": "file_hash",
            "limit": "top_k",
            "k": "top_k",
        },
    )
    registry.register(
        name="list_directory",
        description="List files and directories in path. Supports recursive listing.",
        schema=ListDirectorySchema,
        func=list_directory,
        is_destructive=False,
        domain="fs_read",
        parameter_aliases={"dir": "path", "directory": "path", "folder": "path", "root": "path", "target": "path"},
    )
    registry.register(
        name="find_files",
        description="Find files matching pattern across storage partitions or directory root.",
        schema=FindFilesSchema,
        func=find_files,
        is_destructive=False,
        domain="fs_read",
        parameter_aliases={
            "query": "pattern",
            "name": "pattern",
            "filename": "pattern",
            "q": "pattern",
            "dir": "root",
            "directory": "root",
            "folder": "root",
            "search_dir": "root",
            "path": "root",
            "limit": "max_results",
        },
    )
    registry.register(
        name="read_file",
        description="Read file contents by line range (supports negative EOF indices), tail (last N lines), document conversion, or image.",
        schema=ReadFileSchema,
        func=read_file,
        is_destructive=False,
        domain="fs_read",
        parameter_aliases={
            "filepath": "path",
            "file_path": "path",
            "target_path": "path",
            "filename": "path",
            "file": "path",
            "line_range": "lines",
            "tail_lines": "tail",
            "last_lines": "tail",
            "last_n": "tail",
        },
    )
    registry.register(
        name="grep_files",
        description="Search for pattern in files using ripgrep or regex.",
        schema=GrepFilesSchema,
        func=grep_files,
        is_destructive=False,
        domain="grep",
        parameter_aliases={
            "query": "pattern",
            "q": "pattern",
            "search": "pattern",
            "regex": "pattern",
            "dir": "path",
            "directory": "path",
            "folder": "path",
            "root": "path",
            "glob": "include",
            "file_pattern": "include",
            "limit": "max_results",
        },
    )
    registry.register(
        name="write_file",
        description="Write or append text content to a file.",
        schema=WriteFileSchema,
        func=write_file,
        is_destructive=True,
        domain="fs_write",
        parameter_aliases={
            "filepath": "path",
            "file_path": "path",
            "filename": "path",
            "file": "path",
            "text": "content",
            "body": "content",
            "data": "content",
        },
    )
    registry.register(
        name="patch_file",
        description="Replace an exact text snippet in a file with new text.",
        schema=PatchFileSchema,
        func=patch_file,
        is_destructive=True,
        domain="fs_write",
        parameter_aliases={
            "filepath": "path",
            "file_path": "path",
            "filename": "path",
            "file": "path",
            "old": "old_text",
            "search": "old_text",
            "target": "old_text",
            "find": "old_text",
            "new": "new_text",
            "replace": "new_text",
            "replacement": "new_text",
        },
    )
    registry.register(
        name="copy_file",
        description="Copy a file or directory from source to destination.",
        schema=CopyFileSchema,
        func=copy_file,
        is_destructive=False,
        domain="fs_write",
        parameter_aliases={
            "source": "src",
            "from_path": "src",
            "old_path": "src",
            "path": "src",
            "destination": "dst",
            "dest": "dst",
            "to_path": "dst",
            "new_path": "dst",
            "target": "dst",
        },
    )
    registry.register(
        name="move_file",
        description="Move or rename a file or directory from source to destination.",
        schema=MoveFileSchema,
        func=move_file,
        is_destructive=True,
        domain="fs_write",
        parameter_aliases={
            "source": "src",
            "from_path": "src",
            "old_path": "src",
            "path": "src",
            "destination": "dst",
            "dest": "dst",
            "to_path": "dst",
            "new_path": "dst",
            "new_name": "dst",
            "target": "dst",
        },
    )
    registry.register(
        name="delete_file",
        description="Permanently delete a file or directory.",
        schema=DeleteFileSchema,
        func=delete_file,
        is_destructive=True,
        domain="fs_write",
        parameter_aliases={
            "filepath": "path",
            "file_path": "path",
            "target_path": "path",
            "filename": "path",
            "file": "path",
            "dir": "path",
            "directory": "path",
            "folder": "path",
        },
    )
    registry.register(
        name="create_directory",
        description="Create a directory and any parent directories.",
        schema=CreateDirectorySchema,
        func=create_directory,
        is_destructive=False,
        domain="fs_write",
        parameter_aliases={"dir": "path", "directory": "path", "folder": "path", "target": "path"},
    )
    registry.register(
        name="run_shell",
        description="Execute a shell command with a 60-second timeout.",
        schema=RunShellSchema,
        func=run_shell,
        is_destructive=True,
        domain="shell",
        parameter_aliases={"cmd": "command", "bash": "command", "script": "command", "sh": "command"},
    )
    registry.register(
        name="inspect_file_metadata",
        description="Bulk-extract embedded metadata and tags from media, images, archives, or documents as a compact table.",
        schema=InspectFileMetadataSchema,
        func=inspect_file_metadata,
        is_destructive=False,
        domain="fs_read",
        parameter_aliases={
            "path": "path_or_paths",
            "paths": "path_or_paths",
            "files": "path_or_paths",
            "dir": "path_or_paths",
            "directory": "path_or_paths",
            "folder": "path_or_paths",
            "columns": "fields",
            "tags": "fields",
            "limit": "max_files",
            "max_results": "max_files",
        },
    )
    registry.register(
        name="batch_move_or_copy",
        description="Move or copy multiple files into categorized subfolders or destinations in one confirmation.",
        schema=BatchMoveOrCopySchema,
        func=batch_move_or_copy,
        is_destructive=True,
        domain="fs_write",
        parameter_aliases={
            "op": "operation",
            "mode": "operation",
            "action": "operation",
            "dir": "base_dir",
            "directory": "base_dir",
            "folder": "base_dir",
            "root": "base_dir",
            "path": "base_dir",
            "categories": "groups",
            "folders": "groups",
            "mapping": "groups",
            "files": "items",
            "moves": "items",
        },
    )
    registry.register(
        name="batch_delete_files",
        description="Permanently delete multiple files or directories in a single confirmation.",
        schema=BatchDeleteFilesSchema,
        func=batch_delete_files,
        is_destructive=True,
        domain="fs_write",
        parameter_aliases={
            "files": "paths",
            "items": "paths",
            "targets": "paths",
            "path": "paths",
            "dir": "base_dir",
            "directory": "base_dir",
            "folder": "base_dir",
            "root": "base_dir",
        },
    )
