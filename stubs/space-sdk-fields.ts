// Stub for @hatch/space-sdk/fields (a Bun macro in the Space runtime).
// App.tsx spreads FIELDS.<action>.<field> onto inputs for Space form
// metadata; in the standalone build an empty-props proxy is enough.
function deepEmpty(): unknown {
  return new Proxy(
    {},
    {
      get: () => deepEmpty(),
      ownKeys: () => [],
      getOwnPropertyDescriptor: () => undefined,
    },
  );
}

export function actionFields<T = unknown>(): Record<string, Record<string, object>> {
  return deepEmpty() as Record<string, Record<string, object>>;
}
