-- Run once in Supabase SQL Editor. No anonymous access.
create table if not exists public.ce491_buildings_v4 (
 id uuid primary key default gen_random_uuid(),
 name text not null unique check (length(trim(name)) between 1 and 200),
 created_at timestamptz not null default now()
);
create table if not exists public.ce491_elements_v4 (
 id uuid primary key default gen_random_uuid(),
 building_id uuid not null references public.ce491_buildings_v4(id),
 floor text not null,
 element_code text not null,
 element_type text not null check (element_type in ('Kolon','Kiriş','Perde','Merdiven')),
 confirmed_grade text not null check (confirmed_grade in ('O','A','B','C','D')),
 image_hash text not null,
 photo_path text not null,
 payload jsonb not null,
 created_at timestamptz not null default now(),
 unique(building_id,image_hash)
);
create table if not exists public.ce491_assessments_v4 (
 id uuid primary key default gen_random_uuid(),
 building_id uuid not null references public.ce491_buildings_v4(id),
 payload jsonb not null,
 created_at timestamptz not null default now()
);
alter table public.ce491_buildings_v4 enable row level security;
alter table public.ce491_elements_v4 enable row level security;
alter table public.ce491_assessments_v4 enable row level security;
revoke all on public.ce491_buildings_v4, public.ce491_elements_v4, public.ce491_assessments_v4 from anon, authenticated;
grant select, insert on public.ce491_buildings_v4, public.ce491_elements_v4, public.ce491_assessments_v4 to service_role;
insert into storage.buckets (id,name,public,file_size_limit)
values ('ce491-private-v4','ce491-private-v4',false,15728640)
on conflict (id) do update set public=false, file_size_limit=15728640;
-- Do not create public or anon Storage policies for this bucket.
