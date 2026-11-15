"""Chat bindings retain widgets and plain data, never AiiDA nodes."""


def make_adapter(app):
    from aiidalab_ai_assistant.guided import GuidedFormAdapter

    def view():
        return app.body.children[0]

    def fields():
        current = view()
        result = {"model": app.model}
        if hasattr(current, "inputs"):
            result.update(current.inputs)
            names = (
                "center",
                "sectors",
                "code_pair",
                "label",
                "description",
                "gs_threads",
                "max_nodes",
                "max_total_nodes",
                "max_concurrent_sectors",
                "max_processes",
                "max_threads",
                "wallclock",
                "stop_early",
                "partition",
                "max_segments",
                "max_node_hours",
                "checkpoint_every",
                "max_stalled",
                "max_failed",
            )
        elif hasattr(current, "graph_text"):
            names = ("expression", "parameters", "solver", "site")
            result["graph_text"] = current.graph_text.source
            result["dmrg_order"] = current.dmrg_controls.order
            result.update(
                {"dmrg_" + name: widget for name, widget in current.dmrg_controls.fields.items()}
            )
        else:
            names = (
                "electrons",
                "sz",
                "solver",
                "compare_gap",
                "order",
                "source",
                "preset",
                "import_u",
                "import_t",
                "import_v",
            )
            result.update(current.fields)
        result.update({name: getattr(current, name) for name in names if hasattr(current, name)})
        return result

    def context():
        current = view()
        state = {
            "model_message": app.status.value,
            "status": current.status.value if hasattr(current, "status") else "",
            "result_available": getattr(current, "result", None) is not None,
            "running": getattr(current, "_task", None) is not None,
            "submitted_process_uuid": getattr(current, "submitted_process_uuid", None),
        }
        if hasattr(current, "graph_text"):
            state.update(
                graph=current.editor.value,
                pending_text=current.graph_text.pending,
                text_message=current.graph_text.message.value,
                size_information=current.size_info.value,
                order_information=current.dmrg_controls.order_info.value,
            )
        elif hasattr(current, "source"):
            state.update(
                model_text=current.source.value,
                pending_text=current.source.value != current._applied_source,
                text_message=current.text_status.value,
                graph=current.canvas.value,
                size_information=current.size_info.value,
                order_information=current.order_info.value,
            )
        return state

    def draft_buttons():
        current = view()
        result = {}
        if app.to_graph.layout.display != "none":
            result["edit_chain_as_graph"] = app.to_graph
        if app.to_chain.layout.display != "none":
            result["use_graph_for_chain_workflow"] = app.to_chain
        if hasattr(current, "graph_text"):
            result.update(
                apply_model_text=current.graph_text.apply,
                use_current_graph=current.graph_text.refresh,
                suggest_order=current.dmrg_controls.optimize,
                apply_order=current.dmrg_controls.apply,
                reset_order=current.dmrg_controls.reset,
                export_model_file=current.save_model,
            )
        elif hasattr(current, "source"):
            result.update(
                apply_model_text=current.apply,
                use_current_graph=current.current,
                half_filling=current.half,
                load_example=current.load_preset,
                suggest_order=current.suggest,
                apply_order=current.apply_order,
                paper_order=current.paper_order,
                export_model_file=current.export,
            )
        return result

    def execution_buttons():
        current = view()
        if hasattr(current, "inputs"):
            return {"submit_simulation": current.submit_button}
        return {"solve_model": current.solve_button}

    def export():
        current = view()
        if not hasattr(current, "openbis_export"):
            raise ValueError("Open the completed AiiDA result in Results to prepare its export.")
        current.openbis_export._record_and_review()
        return {
            "source_uuid": current.openbis_export.source_uuid,
            "status": current.openbis_export.status.value,
            "published": False,
        }

    return GuidedFormAdapter(
        "model-hamiltonians",
        fields,
        context=context,
        draft_buttons=draft_buttons,
        execution_buttons=execution_buttons,
        prepare_export=export,
    )


def create_panel(app):
    try:
        from aiidalab_ai_assistant.forms import panel
    except ModuleNotFoundError as exc:
        if exc.name not in {"aiidalab_ai_assistant", "aiidalab_ai_assistant.forms"}:
            raise
        import ipywidgets as ipw

        return ipw.HTML("AI assistant is optional; install aiidalab-ai-assistant to enable it.")
    return panel(make_adapter(app))


def create_result_panel(page, widget):
    try:
        from aiidalab_ai_assistant.forms import FormAdapter, panel
    except ModuleNotFoundError as exc:
        if exc.name not in {"aiidalab_ai_assistant", "aiidalab_ai_assistant.forms"}:
            raise
        import ipywidgets as ipw

        return ipw.HTML("AI assistant is optional; install aiidalab-ai-assistant to enable it.")

    def context():
        return {
            "page": page,
            "process_uuid": getattr(widget, "node_uuid", None),
            "result_uuid": getattr(widget, "result_node_uuid", None),
        }

    def export():
        widget.openbis_export._record_and_review()
        return {
            "source_uuid": widget.openbis_export.source_uuid,
            "status": widget.openbis_export.status.value,
            "published": False,
        }

    return panel(
        FormAdapter(
            "model-hamiltonians",
            lambda: {},
            context=context,
            prepare_export=export if hasattr(widget, "openbis_export") else None,
        )
    )
