import type * as BokehLib from '@bokeh/bokehjs';
import BokehBundle from '@bokeh/bokehjs/build/js/bokeh.esm.min.js';

// BokehJS, loaded from the package's prebuilt ES-module bundle rather than its
// per-module lib build (the package's `main`), typed by the lib's declarations.
//
// The lib build of @bokeh/bokehjs 3.9.1 is broken for categorical axes: its
// compiled CategoricalScale declares `source_range;` as a class field, which
// gives every instance an own `undefined` property that shadows the accessor
// Bokeh's property system installs on the prototype. Any figure over a
// FactorRange (match_arms' Arms tab) then throws "Cannot read properties of
// undefined (reading 'start')" while embedding. The prebuilt bundle -- the same
// code Python bokeh's own resources serve -- has no such field.
const Bokeh = BokehBundle as typeof BokehLib;
export default Bokeh;
