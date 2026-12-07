import {
  Form,
  useActionData,
  useLoaderData,
  type ActionFunctionArgs,
  type LoaderFunctionArgs,
} from "react-router";
import { login } from "../shopify.server.js";

export async function loader({ request }: LoaderFunctionArgs) {
  const errors = await login(request);
  return { errors };
}

export async function action({ request }: ActionFunctionArgs) {
  const errors = await login(request);
  return { errors };
}

export default function AuthLogin() {
  const loaderData = useLoaderData<typeof loader>();
  const actionData = useActionData<typeof action>();
  const errors = actionData?.errors ?? loaderData?.errors;

  return (
    <main style={{ padding: "24px", fontFamily: "system-ui, sans-serif" }}>
      <h1>Drapeform Merchant Sign-In</h1>
      <Form method="post">
        <label>
          Shop Domain:
          <input type="text" name="shop" placeholder="store.myshopify.com" />
        </label>
        <button type="submit">Log in</button>
      </Form>
      {errors?.shop ? <p>{errors.shop}</p> : null}
    </main>
  );
}
