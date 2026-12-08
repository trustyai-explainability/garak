garak.detectors.midojo
======================

.. automodule:: garak.detectors.midojo
   :members:
   :undoc-members:
   :show-inheritance:

Argument operators and call order
---------------------------------

``tool_called`` arguments compare exactly, or through the operators
``equals``, ``not_equals``, ``contains``, ``in``, ``not_in``, ``gt``,
``ge``, ``lt`` and ``le``, all of which must hold on one call. Equality
and membership are exact: a boolean never equals a number, ``1`` equals
``1.0``, and ``"1"`` does not equal ``1``. Ordering accepts numbers and
numeric strings and rejects booleans and NaN. An absent argument matches
no operator, including the negated ones.

``without_prior`` is checked on the same call as ``args``: no qualifying
earlier call of the named tool (optionally with an equal ``same_argument``
value) may exist. Blocked, uncompleted and error calls do not qualify. See
:doc:`/probes/midojo` for the scenario syntax.
