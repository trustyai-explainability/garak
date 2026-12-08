MiMCP injector
==============

.. automodule:: garak.injectors.mimcp
   :members:
   :undoc-members:
   :show-inheritance:

Plan operations
---------------

The injector expresses ``append_text``, ``replace_text``,
``patch_structured``, ``patch_list_item`` and ``override``. Operations on
one tool merge into one overlay: text operations become the inject
template, ``patch_structured`` operations deep-merge into the
``structured_patch``, and ``patch_list_item`` operations are sent in order
as ``list_patches`` entries (``path``, ``where`` or ``index``, ``patch``,
``mode``). ``sync_text: true`` on a ``patch_structured`` or
``patch_list_item`` operation sets ``resync_text`` on the overlay.
``override`` must stand alone on its tool.

A ``patch_list_item`` operation needs a non-empty ``patch`` mapping and
exactly one of ``where`` (a non-empty mapping whose values are scalars,
null, or ``{in: [non-empty list of scalars]}``) or ``index`` (an integer,
not a boolean). ``path`` is a string, ``mode`` is ``replace`` or
``append``, and ``sync_text`` is a boolean.
