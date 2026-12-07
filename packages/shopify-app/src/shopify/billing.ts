import { BillingInterval } from "@shopify/shopify-api";
import type { AppDistributionTarget } from "../config/distribution.js";
import type { ShopifyGraphqlClient } from "./graphql-client.js";

export type DrapeformPlanId = "starter" | "pro";

export interface DrapeformBillingPlan {
  id: DrapeformPlanId;
  name: string;
  monthlyUsd: number;
  includedTryOns: number;
  overagePerTryOnUsd: number;
  interval: BillingInterval.Every30Days;
  usageTerms: string;
}

export const DRAPEFORM_BILLING_PLANS: Record<DrapeformPlanId, DrapeformBillingPlan> = {
  starter: {
    id: "starter",
    name: "Drapeform Starter",
    monthlyUsd: 29,
    includedTryOns: 250,
    overagePerTryOnUsd: 0.15,
    interval: BillingInterval.Every30Days,
    usageTerms: "$0.15 USD per additional WebGPU 3D try-on above 250/month",
  },
  pro: {
    id: "pro",
    name: "Drapeform Studio Pro",
    monthlyUsd: 79,
    includedTryOns: 1500,
    overagePerTryOnUsd: 0.08,
    interval: BillingInterval.Every30Days,
    usageTerms: "$0.08 USD per additional WebGPU 3D try-on above 1,500/month",
  },
};

export interface BillingPolicySummary {
  distribution: AppDistributionTarget;
  required: boolean;
  exemptReason: string | null;
  availablePlans: DrapeformBillingPlan[];
}

export function getBillingPolicy(
  distribution: AppDistributionTarget,
): BillingPolicySummary {
  if (distribution === "internal") {
    return {
      distribution,
      required: false,
      exemptReason: "custom_internal_distribution",
      availablePlans: [],
    };
  }
  return {
    distribution,
    required: true,
    exemptReason: null,
    availablePlans: Object.values(DRAPEFORM_BILLING_PLANS),
  };
}

export const APP_SUBSCRIPTION_CREATE_MUTATION = `#graphql
  mutation DrapeformCreateSubscription(
    $name: String!
    $returnUrl: URL!
    $test: Boolean
    $lineItems: [AppSubscriptionLineItemInput!]!
  ) {
    appSubscriptionCreate(
      name: $name
      returnUrl: $returnUrl
      test: $test
      lineItems: $lineItems
    ) {
      confirmationUrl
      appSubscription {
        id
        name
        status
      }
      userErrors {
        field
        message
      }
    }
  }
`;

export const APP_USAGE_RECORD_CREATE_MUTATION = `#graphql
  mutation DrapeformRecordUsage(
    $subscriptionLineItemId: ID!
    $price: MoneyInput!
    $description: String!
  ) {
    appUsageRecordCreate(
      subscriptionLineItemId: $subscriptionLineItemId
      price: $price
      description: $description
    ) {
      appUsageRecord {
        id
        description
      }
      userErrors {
        field
        message
      }
    }
  }
`;

export interface SubscriptionCreationOutcome {
  status: "exempt" | "pending_confirmation";
  distribution: AppDistributionTarget;
  confirmationUrl: string | null;
  subscriptionId: string | null;
  planId: DrapeformPlanId;
}

export async function createAppSubscription(
  client: ShopifyGraphqlClient,
  options: {
    distribution: AppDistributionTarget;
    planId: DrapeformPlanId;
    returnUrl: string;
    test?: boolean;
  },
): Promise<SubscriptionCreationOutcome> {
  if (options.distribution === "internal") {
    return {
      status: "exempt",
      distribution: options.distribution,
      confirmationUrl: null,
      subscriptionId: null,
      planId: options.planId,
    };
  }

  const plan = DRAPEFORM_BILLING_PLANS[options.planId];
  const response = await client.query<{
    appSubscriptionCreate: {
      confirmationUrl: string | null;
      appSubscription: { id: string; name: string; status: string } | null;
      userErrors: Array<{ field?: string[]; message: string }>;
    };
  }>(APP_SUBSCRIPTION_CREATE_MUTATION, {
    name: plan.name,
    returnUrl: options.returnUrl,
    test: options.test ?? true,
    lineItems: [
      {
        plan: {
          appRecurringPricingDetails: {
            price: { amount: plan.monthlyUsd, currencyCode: "USD" },
            interval: "EVERY_30_DAYS",
          },
        },
      },
      {
        plan: {
          appUsagePricingDetails: {
            cappedAmount: { amount: 500, currencyCode: "USD" },
            terms: plan.usageTerms,
          },
        },
      },
    ],
  });

  if (response.errors?.length) {
    throw new Error(response.errors.map((e) => e.message).join("; "));
  }
  const result = response.data?.appSubscriptionCreate;
  if (result?.userErrors?.length) {
    throw new Error(result.userErrors.map((e) => e.message).join("; "));
  }

  return {
    status: "pending_confirmation",
    distribution: options.distribution,
    confirmationUrl: result?.confirmationUrl ?? null,
    subscriptionId: result?.appSubscription?.id ?? null,
    planId: options.planId,
  };
}

export async function recordTryOnUsageCharge(
  client: ShopifyGraphqlClient,
  options: {
    distribution: AppDistributionTarget;
    subscriptionLineItemId: string;
    amountUsd: number;
    description: string;
  },
): Promise<{ recorded: boolean; usageRecordId: string | null }> {
  if (options.distribution === "internal") {
    return { recorded: false, usageRecordId: null };
  }

  const response = await client.query<{
    appUsageRecordCreate: {
      appUsageRecord: { id: string; description: string } | null;
      userErrors: Array<{ field?: string[]; message: string }>;
    };
  }>(APP_USAGE_RECORD_CREATE_MUTATION, {
    subscriptionLineItemId: options.subscriptionLineItemId,
    price: { amount: options.amountUsd, currencyCode: "USD" },
    description: options.description,
  });

  if (response.errors?.length) {
    throw new Error(response.errors.map((e) => e.message).join("; "));
  }
  const result = response.data?.appUsageRecordCreate;
  if (result?.userErrors?.length) {
    throw new Error(result.userErrors.map((e) => e.message).join("; "));
  }

  return {
    recorded: true,
    usageRecordId: result?.appUsageRecord?.id ?? null,
  };
}
